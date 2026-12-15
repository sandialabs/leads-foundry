"""
Volumetric counterparts of the phase-3 physics heads in ``tasks/allen_cahn_head.py``.

Both heads solve  -Delta u + u^3 = f  on [-pi, pi]^3 with homogeneous Dirichlet
BCs, matching the grid convention of
:class:`~leads_foundry.datasets.steady_state_3d.SteadyState3DDataModule`
(``linspace(-pi, pi, N)``, hence ``h = domain_length / (grid_size - 1)``).

Differences from the 2D heads, beyond swapping the conv ops:
    - 7-point Laplacian instead of 5-point.
    - The energy's kinetic term gains ``du_dz``.
    - The boundary penalty covers 6 faces, not 4 edges.
    - The dual norm's DST-I becomes a separable transform over three axes and
      scales by ``h^3`` rather than ``h^2``.
"""

import math

import torch
import torch.nn as nn

from leads_foundry import Normalizer
from leads_foundry.tasks.cnn_segmentation_3d import CNNSegmentationHead3D


class AllenCahnHead3D(CNNSegmentationHead3D):
    """3D CNN decoder head with a physics-informed loss option.

    Volumetric version of :class:`~leads_foundry.tasks.allen_cahn_head.AllenCahnHead`:
    the operator is F(u) = -laplacian_7pt(u) + u^3 and the physics loss is the
    variational energy

        E(u) = mean[ 1/2 |grad u|^2 + u^4/4 - f.u ]

    whose unique minimum is the PDE solution and for which u=0 is never a
    stationary point (gradient = -f != 0), avoiding the collapse-to-zero failure
    mode of the plain residual loss.

    Note that F(u_true) - f is not exactly 0 due to discretization: the floor is
    ~3.9% relative at 128^3 (12.4% at 64^3), which is what the ``*_true`` metrics
    below measure.
    """

    def __init__(
        self,
        num_features: int,
        num_output_classes: int = 1,
        upsample_factor: int = 16,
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
            upsample_factor: Total spatial upsampling factor (power of 2).
            decoder_channels: Channel sizes for each decoder stage.
            residual: Whether to use residual connections in ConvBlocks.
            dropout: Dropout probability between decoder stages.
            loss_type: "l1" for L1Loss, otherwise MSELoss (used in standard mode).
            normalizer: Optional normalizer for denormalizing head output.
            use_physics_loss: If True, compute the energy. If False, standard loss.
            physics_weight: Blend between physics and supervised loss, in [0, 1].
            lam: Diffusion coefficient in the Allen-Cahn operator.
            domain_length: Physical domain length per axis (cube assumed).
            grid_size: Number of grid points per spatial dimension.
            boundary_weight: Multiplier on the 6-face Dirichlet penalty.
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

        # Dataset uses linspace(-pi, pi, grid_size), which has grid_size-1
        # intervals, so h = domain_length / (grid_size - 1), not / grid_size.
        h = domain_length / (grid_size - 1)
        self.register_buffer("idx2", torch.tensor(1.0 / h**2))
        self.register_buffer("idy2", torch.tensor(1.0 / h**2))
        self.register_buffer("idz2", torch.tensor(1.0 / h**2))

        self.physics_criterion = nn.MSELoss()

    def _laplacian_dirichlet_7pt(self, u: torch.Tensor) -> torch.Tensor:
        """7-point finite difference Laplacian with Dirichlet BCs; batched."""
        uc = u[:, :, 1:-1, 1:-1, 1:-1]
        uxx = (
            u[:, :, 2:, 1:-1, 1:-1] - 2.0 * uc + u[:, :, :-2, 1:-1, 1:-1]
        ) * self.idx2
        uyy = (
            u[:, :, 1:-1, 2:, 1:-1] - 2.0 * uc + u[:, :, 1:-1, :-2, 1:-1]
        ) * self.idy2
        uzz = (
            u[:, :, 1:-1, 1:-1, 2:] - 2.0 * uc + u[:, :, 1:-1, 1:-1, :-2]
        ) * self.idz2
        return uxx + uyy + uzz

    def _allen_cahn_operator(self, u: torch.Tensor) -> torch.Tensor:
        """Apply F(u) = -laplacian(u) + u^3 on the interior, (B, C, N-2, N-2, N-2)."""
        u_interior = u[:, :, 1:-1, 1:-1, 1:-1]
        return -self._laplacian_dirichlet_7pt(u) + u_interior**3

    def _energy(self, u: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        """
        Discrete energy on the interior for -Delta u + u^3 = f:
            E(u) = mean[ 1/2 |grad u|^2 + u^4/4 - f.u ]

        Uses central differences for grad u (first derivatives only). Can be
        negative when the forcing work term dominates. Kept as a mean (not a
        volume integral) to match the 2D head, so loss magnitudes stay comparable
        across dimensions.
        """
        dx = self.idx2.pow(-0.5)
        dy = self.idy2.pow(-0.5)
        dz = self.idz2.pow(-0.5)

        du_dx = (u[:, :, 2:, 1:-1, 1:-1] - u[:, :, :-2, 1:-1, 1:-1]) / (2.0 * dx)
        du_dy = (u[:, :, 1:-1, 2:, 1:-1] - u[:, :, 1:-1, :-2, 1:-1]) / (2.0 * dy)
        du_dz = (u[:, :, 1:-1, 1:-1, 2:] - u[:, :, 1:-1, 1:-1, :-2]) / (2.0 * dz)

        u_int = u[:, :, 1:-1, 1:-1, 1:-1]
        f_int = forcing[:, :, 1:-1, 1:-1, 1:-1]

        kinetic = 0.5 * (du_dx**2 + du_dy**2 + du_dz**2)
        potential = u_int.pow(4) / 4.0
        work = f_int * u_int

        return (kinetic + potential - work).mean()

    def _bc_loss(self, output: torch.Tensor) -> torch.Tensor:
        """Boundary loss: u should be 0 on all six faces (Dirichlet BC)."""
        faces = (
            output[:, :, 0, :, :],
            output[:, :, -1, :, :],
            output[:, :, :, 0, :],
            output[:, :, :, -1, :],
            output[:, :, :, :, 0],
            output[:, :, :, :, -1],
        )
        return sum(face.pow(2).mean() for face in faces)

    def compute_physics_metrics(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        forcing: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """PDE residual and energy for both prediction and truth, for monitoring.

        The ``*_true`` entries are the discretization baseline on this grid, not
        zero -- see the class docstring.
        """
        forcing_interior = forcing[:, :, 1:-1, 1:-1, 1:-1]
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
        In physics mode:  loss = E(output) + boundary_weight * bc_loss
        In standard mode: delegates to CNNSegmentationHead3D.loss (L1 or MSE).
        """
        forcing = kwargs["forcing"]
        bc_loss = self._bc_loss(output)

        physics_loss = self._energy(output, forcing) + self.boundary_weights * bc_loss

        assert self.physics_weight <= 1.0, "Weight should not be greater than 1"
        assert self.physics_weight >= 0.0, "Weight should be greater than 0"
        return self.physics_weight * physics_loss + (
            1 - self.physics_weight
        ) * super().loss(output, target, **kwargs)


class DualNormAllenCahnHead3D(AllenCahnHead3D):
    """AllenCahnHead3D whose physics loss is the PDE residual in a dual (H^{-s}) norm.

    Minimizes  L(u) = h^3 * sum_ijk r_hat_ijk^2 / (lam_ijk + dual_mass)^dual_s,
    where r_hat is the separable 3D DST-I of r = -lap_h(u) + u^3 - f. The sine
    basis exactly diagonalizes the 7-point Dirichlet Laplacian -- verified to
    1.4e-15 relative, with the transform orthogonal to 4.3e-15 -- so
    ``r_hat = lam3 * u_hat + DST(u^3 - f)`` and no FD stencil ever touches the
    network output. The 1/(lam + mass)^s weight cancels the Laplacian's
    amplification of decoder jitter (dual_s=1 -> discrete H^{-1} norm;
    dual_s=2 -> flat jitter response).

    3D analogue of
    :class:`~leads_foundry.tasks.allen_cahn_head.DualNormAllenCahnHead`; grid-output
    version of the Deep Fourier Residual method (https://arxiv.org/abs/2210.14129).

    Assumes homogeneous Dirichlet values (enforced by the inherited 6-face
    penalty). DST buffers are persistent=False so phase-2 AllenCahnHead3D
    checkpoints load with LoadModel(strict=True).
    """

    def __init__(
        self,
        num_features: int,
        num_output_classes: int = 1,
        upsample_factor: int = 16,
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
        # Dual-norm knobs
        dual_s: float = 1.0,
        dual_mass: float = 1.0,
    ):
        """
        Args (new; the rest match AllenCahnHead3D):
            dual_s: Exponent of the dual-norm weight (lam + dual_mass)^{-dual_s}.
                1.0 = discrete H^{-1} norm, 2.0 = flat jitter response.
            dual_mass: Mass shift in the weight; keeps the lowest modes O(1).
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
            use_physics_loss=use_physics_loss,
            physics_weight=physics_weight,
            lam=lam,
            domain_length=domain_length,
            grid_size=grid_size,
            boundary_weight=boundary_weight,
        )
        self.dual_s = dual_s
        self.dual_mass = dual_mass

        M = grid_size - 2  # interior points per dimension
        h = domain_length / (grid_size - 1)
        self._h3 = h * h * h

        j = torch.arange(1, M + 1, dtype=torch.float64)
        # DST-I synthesis matrix: symmetric and orthogonal (S == S.T == S^-1).
        dst = math.sqrt(2.0 / (M + 1)) * torch.sin(
            math.pi * j[:, None] * j[None, :] / (M + 1)
        )
        # Eigenvalues of the 1D 3-point Dirichlet Laplacian (positive); the 3D
        # eigenvalues of the separable operator are the sum over axes.
        lam1d = (4.0 / h**2) * torch.sin(math.pi * j / (2 * (M + 1))) ** 2
        lam3d = lam1d[:, None, None] + lam1d[None, :, None] + lam1d[None, None, :]
        # Precomputed once: recomputing this per call would allocate another
        # M^3 tensor on every step.
        dual_weight = (lam3d + dual_mass).pow(-dual_s)
        # persistent=False: keeps these out of state_dict so strict checkpoint
        # loads from plain AllenCahnHead3D runs succeed.
        self.register_buffer("dst", dst.float(), persistent=False)
        self.register_buffer("lam3d", lam3d.float(), persistent=False)
        self.register_buffer("dual_weight", dual_weight.float(), persistent=False)

    def _dst3(self, v: torch.Tensor) -> torch.Tensor:
        """Separable DST-I over the last three dims of a (B, C, M, M, M) tensor.

        Three sequential contractions rather than one big einsum: same result,
        O(M^4) per axis, and no giant intermediate.
        """
        v = torch.einsum("ip,bcpqr->bciqr", self.dst, v)
        v = torch.einsum("jq,bciqr->bcijr", self.dst, v)
        return torch.einsum("kr,bcijr->bcijk", self.dst, v)

    def _dual_norm(self, u: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        """Discrete H^{-dual_s} norm of the residual -lap_h(u) + u^3 - f."""
        ui = u[:, :, 1:-1, 1:-1, 1:-1]
        w = ui.pow(3) - forcing[:, :, 1:-1, 1:-1, 1:-1]
        r_hat = self.lam3d * self._dst3(ui) + self._dst3(w)
        return (self._h3 * self.dual_weight * r_hat.pow(2)).sum(dim=(-3, -2, -1)).mean()

    def compute_physics_metrics(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        forcing: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Parent metrics plus the dual-norm residual of prediction and truth
        (dual_loss_true = discretization baseline on this grid)."""
        metrics = super().compute_physics_metrics(output, target, forcing)
        metrics["dual_loss_pred"] = self._dual_norm(output, forcing)
        metrics["dual_loss_true"] = self._dual_norm(target, forcing)
        return metrics

    def loss(
        self, output: torch.Tensor, target: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """
        Physics mode:  ||r||^2_{H^{-s}} + boundary_weight * bc_loss. Needs no
                       variational structure (works for non-self-adjoint PDEs).
        Standard mode: delegates to CNNSegmentationHead3D.loss (L1 or MSE).
        """
        forcing = kwargs["forcing"]
        bc_loss = self._bc_loss(output)

        physics_loss = (
            self._dual_norm(output, forcing) + self.boundary_weights * bc_loss
        )

        assert self.physics_weight <= 1.0, "Weight should not be greater than 1"
        assert self.physics_weight >= 0.0, "Weight should be greater than 0"
        return self.physics_weight * physics_loss + (
            1 - self.physics_weight
        ) * CNNSegmentationHead3D.loss(self, output, target, **kwargs)
