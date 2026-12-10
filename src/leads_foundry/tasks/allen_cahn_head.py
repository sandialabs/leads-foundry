import math
import torch
import torch.nn as nn
from leads_foundry.tasks.cnn_segmentation import CNNSegmentationHead
from leads_foundry import Normalizer


class AllenCahnHead(CNNSegmentationHead):
    """CNN segmentation head with a physics-informed loss option.

    Allows for "post-finetuning" using OOD with physics informed FDM operator
        F(u) = -laplacian_5pt(u) + u^3

    The PDE solved is: -Δu + u³ = f

    Two loss modes controlled by ``use_physics_loss``:
        True  -> physics loss:  ||F(seg(backbone_feats)) - f||^2
        False -> standard loss: ||seg(backbone_feats) - u_true||^2

    Note that F(u_true) - f is not exactly 0 due to discretization
    """

    def __init__(
        self,
        num_features: int,
        num_output_classes: int = 1,
        upsample_factor: int = 8,
        decoder_channels: list[int] | None = None,
        residual: bool = True,
        dropout: float = 0.1,
        loss_type: str = "l1",
        normalizer: Normalizer | None = None,
        # Physics coefs
        use_physics_loss: bool = False,
        physics_weight: float = 0.0,
        lam: float = 0.1,
        domain_length: float = 2 * math.pi,
        grid_size: int = 128,
        boundary_weight: float = 100,
    ):
        """
        Args:
            num_features: Number of channels from backbone output.
            num_output_classes: Number of output channels (1 for regression).
            upsample_factor: Total spatial upsampling factor (must be a power of 2).
            decoder_channels: Channel sizes for each decoder stage.
            residual: Whether to use residual connections in ConvBlocks.
            dropout: Dropout probability between decoder stages.
            loss_type: "l1" for L1Loss, otherwise MSELoss (used in standard mode).
            normalizer: Optional normalizer for denormalizing head output.
            use_physics_loss: If True, compute ||F(u) - f||^2. If False, standard loss.
            lam: Diffusion coefficient in the Allen-Cahn operator.
            domain_length: Physical domain length (assumes square, periodic domain).
            grid_size: Number of grid points per spatial dimension.
        """
        super().__init__(
            num_features=num_features,
            num_output_classes=num_output_classes,
            upsample_factor=upsample_factor,
            decoder_channels=decoder_channels,
            residual=residual,
            dropout=dropout,
            loss_type=loss_type,
            normalizer=normalizer,
        )
        self.use_physics_loss = use_physics_loss
        self.physics_weight = physics_weight
        self.lam = lam
        self.boundary_weights = boundary_weight

        # Dataset uses np.linspace(-π, π, grid_size), which has grid_size-1 intervals,
        # so h = domain_length / (grid_size - 1), not / grid_size.
        dx = domain_length / (grid_size - 1)
        dy = domain_length / (grid_size - 1)
        self.register_buffer("idx2", torch.tensor(1.0 / dx**2))
        self.register_buffer("idy2", torch.tensor(1.0 / dy**2))

        self.physics_criterion = nn.MSELoss()

    def _laplacian_dirichlet_5pt(self, u: torch.Tensor) -> torch.Tensor:
        """
        5-point finite difference Laplacian with Dirichlet BCs; batched
        """
        uc = u[:, :, 1:-1, 1:-1]
        uxx = (u[:, :, 2:, 1:-1] - 2.0 * uc + u[:, :, :-2, 1:-1]) * self.idx2
        uyy = (u[:, :, 1:-1, 2:] - 2.0 * uc + u[:, :, 1:-1, :-2]) * self.idy2
        return uxx + uyy

    def _allen_cahn_operator(self, u: torch.Tensor) -> torch.Tensor:
        """
        Apply operator F(u) = -laplacian(u) + u^3.

        Returns:
            F(u) on the interior, shape (B, C, H-2, W-2).
        """
        u_interior = u[:, :, 1:-1, 1:-1]
        return -self._laplacian_dirichlet_5pt(u) + u_interior**3

    def _energy(self, u: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        """
        Discrete energy on the interior for -Δu + u³ = f:
            E(u) = mean[ 1/2 |∇u|² + u⁴/4 - f·u ]

        Uses central differences for ∇u (first-order only).
        Can be negative when the forcing work term dominates.
        """
        dx = self.idx2.pow(-0.5)
        dy = self.idy2.pow(-0.5)

        du_dx = (u[:, :, 2:, 1:-1] - u[:, :, :-2, 1:-1]) / (2.0 * dx)
        du_dy = (u[:, :, 1:-1, 2:] - u[:, :, 1:-1, :-2]) / (2.0 * dy)

        u_int = u[:, :, 1:-1, 1:-1]
        f_int = forcing[:, :, 1:-1, 1:-1]

        kinetic = 0.5 * (du_dx**2 + du_dy**2)
        potential = u_int.pow(4) / 4.0
        work = f_int * u_int

        return (kinetic + potential - work).mean()

    # def loss(self, output: torch.Tensor, target: torch.Tensor, *, forcing = None) -> torch.Tensor:
    #     """
    #     Compute loss.

    #     In physics mode:  loss = ||F(output) - forcing_interior||^2
    #                       where F is the Allen-Cahn operator applied to the
    #                       segmentation prediction, and target is cropped to
    #                       match the interior.
    #     In standard mode: delegates to CNNSegmentationHead.loss (L1 or MSE).
    #     """
    #     if self.use_physics_loss:
    #         Fu = self._allen_cahn_operator(output)
    #         forcing_interior = forcing[:, :, 1:-1, 1:-1]
    #         pde_loss = self.physics_criterion(Fu, forcing_interior) / (forcing_interior.pow(2).mean() + 1e-8)

    #         # Boundary loss: u should be 0 on all edges
    #         top    = output[:, :, 0, :]
    #         bottom = output[:, :, -1, :]
    #         left   = output[:, :, :, 0]
    #         right  = output[:, :, :, -1]
    #         bc_loss = (top.pow(2).mean() + bottom.pow(2).mean() +
    #                     left.pow(2).mean() + right.pow(2).mean())

    #         return pde_loss + 1 * bc_loss
    #     return super().loss(output, target)

    def compute_physics_metrics(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        forcing: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """PDE residual loss for both predicted and true solution, for monitoring.

        Returns:
            pde_loss_pred: ||F(u_pred) - f||^2 on the interior
            pde_loss_true: ||F(u_true) - f||^2 on the interior (discretization baseline)
        """
        forcing_interior = forcing[:, :, 1:-1, 1:-1]
        Fu_pred = self._allen_cahn_operator(output)
        Fu_true = self._allen_cahn_operator(target)
        return {
            "pde_loss_pred": self.physics_criterion(Fu_pred, forcing_interior),
            "pde_loss_true": self.physics_criterion(Fu_true, forcing_interior),
            "energy_pred": self._energy(output, forcing),
            "energy_true": self._energy(target, forcing),
        }

    def loss(
        self, output: torch.Tensor, target: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """
        Compute loss.

        In physics mode:  loss = E(output) + boundary_weight * bc_loss
                          where E(u) = mean[½|∇u|² + u⁴/4 − f·u] is the
                          variational energy functional.  Its unique minimum
                          is the PDE solution, and u=0 is never a stationary
                          point (gradient = −f ≠ 0), which prevents the
                          collapse-to-zero failure mode of the plain PDE
                          residual loss ||F(u) − f||².
        In standard mode: delegates to CNNSegmentationHead.loss (L1 or MSE).
        """
        forcing = kwargs["forcing"]

        # Boundary loss: u should be 0 on all edges (Dirichlet BC)
        top = output[:, :, 0, :]
        bottom = output[:, :, -1, :]
        left = output[:, :, :, 0]
        right = output[:, :, :, -1]
        bc_loss = (
            top.pow(2).mean()
            + bottom.pow(2).mean()
            + left.pow(2).mean()
            + right.pow(2).mean()
        )

        physics_loss = self._energy(output, forcing) + self.boundary_weights * bc_loss

        assert self.physics_weight <= 1.0, "Weight should not be greater than 1"
        assert self.physics_weight >= 0.0, "Weight should be greater than 0"
        return self.physics_weight * physics_loss + (
            1 - self.physics_weight
        ) * super().loss(output, target, **kwargs)
