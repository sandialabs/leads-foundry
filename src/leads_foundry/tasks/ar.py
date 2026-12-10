"""
Autoregressive training tasks for 1D PDEs.
"""

import torch
import torch.nn as nn

from torch import Tensor
from typing import Tuple, List, Optional, cast

from leads_foundry import TaskHead, Tokenizer, Task, Backbone, Output


# =============================================================================
# Tokenizer: handles normalization + patchification
# =============================================================================


class PDE1DTokenizer(Tokenizer):
    """
    Tokenizes 1D PDE fields into transformer-ready tokens.

    Pipeline: normalize → patchify → linear projection → add positional encoding
    """

    def __init__(
        self,
        patch_size: int = 16,
        d_model: int = 256,
        max_patches: int = 256,
        include_stat_token: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.max_patches = max_patches
        self.include_stat_token = include_stat_token
        self.eps = eps

        # Patch projection: patch_size → d_model
        self.patch_proj = nn.Linear(patch_size, d_model)

        # Learnable positional embeddings
        self.pos_embed = nn.Parameter(torch.randn(max_patches, d_model) * 0.02)

        # Statistics encoder (projects normalization stats into a token)
        if include_stat_token:
            self.stat_proj = nn.Linear(4, d_model)  # mean, std, min, max

    def compute_stats(self, u: Tensor) -> Tensor:
        """Compute normalization statistics. Shape: (B, 4)"""
        return torch.stack(
            [
                u.mean(dim=-1),
                u.std(dim=-1) + self.eps,
                u.min(dim=-1).values,
                u.max(dim=-1).values,
            ],
            dim=-1,
        )

    def normalize(self, u: Tensor, stats: Tensor) -> Tensor:
        """Instance normalization using precomputed stats."""
        mean = stats[:, 0:1]  # (B, 1)
        std = stats[:, 1:2]  # (B, 1)
        return (u - mean) / std

    def patchify(self, u: Tensor) -> Tensor:
        """
        Reshape (B, N) → (B, num_patches, patch_size)

        Assumes N is divisible by patch_size. Pad if needed in practice.
        """
        B, N = u.shape
        assert N % self.patch_size == 0, (
            f"N={N} not divisible by patch_size={self.patch_size}"
        )
        num_patches = N // self.patch_size
        return u.view(B, num_patches, self.patch_size)

    def forward(self, u: Tensor, **kwargs) -> Output:
        """
        Args:
            u: (B, N) raw PDE field
            **kwargs: Additional arguments (passed through)

        Returns:
            (tokens, aux_dict) where:
                tokens: (B, S, d_model) where S = num_patches (+ 1 if stat token)
                aux_dict: Contains stats, num_patches, patch_size for reconstruction
        """
        B, N = u.shape
        stats = self.compute_stats(u)  # (B, 4)
        u_norm = self.normalize(u, stats)  # (B, N)

        # Patchify
        patches = self.patchify(u_norm)  # (B, num_patches, patch_size)
        num_patches = patches.shape[1]

        # Project patches to d_model
        tokens = self.patch_proj(patches)  # (B, num_patches, d_model)
        tokens = tokens + self.pos_embed[:num_patches]

        # Optionally prepend statistics token
        if self.include_stat_token:
            stat_token = self.stat_proj(stats).unsqueeze(1)  # (B, 1, d_model)
            tokens = torch.cat([stat_token, tokens], dim=1)

        # Package auxiliary data for downstream components
        aux = {
            "stats": stats,
            "num_patches": num_patches,
            "patch_size": self.patch_size,
            **kwargs,  # Pass through any incoming kwargs
        }

        return tokens, aux


# =============================================================================
# Task Head: projects latent back to physical space
# =============================================================================


class ARTaskHead(TaskHead):
    """
    Autoregressive prediction head.

    Takes transformer latent and predicts next timestep in physical space.
    Handles denormalization using input statistics.
    """

    def __init__(
        self,
        d_model: int = 256,
        patch_size: int = 16,
        num_patches: int = 64,
        hidden_dim: Optional[int] = None,
        include_stat_token: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.include_stat_token = include_stat_token

        hidden_dim = hidden_dim or d_model * 2

        # Project each patch token back to patch_size
        self.head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, patch_size),
        )

        # Loss in normalized space (scale-invariant)
        self.loss_fn = nn.MSELoss()

    def forward(self, latent: Tensor, **kwargs) -> Tensor:
        """
        Args:
            latent: (B, S, d_model) transformer output
            **kwargs: Must contain 'stats' for denormalization

        Returns:
            u_pred: (B, N) predicted next timestep in physical space
        """
        stats = kwargs["stats"]
        B = latent.shape[0]

        # Skip stat token if present
        if self.include_stat_token:
            patch_latents = latent[:, 1:, :]  # (B, num_patches, d_model)
        else:
            patch_latents = latent

        # Project to patch predictions
        patch_preds = self.head(patch_latents)  # (B, num_patches, patch_size)

        # Reshape to (B, N)
        u_pred_norm = patch_preds.reshape(B, -1)  # (B, N) in normalized space

        # Denormalize
        mean = stats[:, 0:1]
        std = stats[:, 1:2]
        u_pred = u_pred_norm * std + mean

        return u_pred

    def loss(
        self,
        u_pred: Tensor,
        u_target: Tensor,
        stats: Optional[Tensor] = None,
        normalize_loss: bool = True,
    ) -> Tensor:
        """
        Compute loss, optionally in normalized space for scale-invariance.

        Args:
            u_pred: (B, N) predicted field
            u_target: (B, N) target field
            stats: (B, 4) normalization statistics
            normalize_loss: If True, compute loss in normalized space
        """
        if normalize_loss and stats is not None:
            # Compute loss in normalized space
            mean = stats[:, 0:1]
            std = stats[:, 1:2]
            u_pred_norm = (u_pred - mean) / std
            u_target_norm = (u_target - mean) / std
            return self.loss_fn(u_pred_norm, u_target_norm)
        else:
            return self.loss_fn(u_pred, u_target)


# =============================================================================
# Task: Autoregressive training
# =============================================================================


class ARTask(Task):
    """
    Autoregressive task for 1D PDE prediction.

    Predicts u(t+1) given u(t) using transformer backbone.
    """

    def __init__(
        self,
        backbone: Backbone,
        taskhead: TaskHead | List[TaskHead],
        tokenizer: Tokenizer | None = None,
        preprocess=None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        **kwargs,
    ):
        super().__init__(
            backbone=backbone,
            taskhead=taskhead,
            tokenizer=tokenizer,
            preprocess=preprocess,
            **kwargs,
        )
        self._optimizer = optimizer

        # Ignore module attributes - already saved by PyTorch
        self.save_hyperparameters(
            ignore=["backbone", "taskhead", "tokenizer", "preprocess"]
        )

    def training_step(self, batch: Tuple[Tensor, Tensor], batch_idx: int):
        """
        Training step for autoregressive prediction.

        Args:
            batch: (u_t, u_t1) where u_t is input and u_t1 is target
            batch_idx: Batch index
        """
        u_t, u_t1 = batch

        # Pipeline: u_t → tokenizer → backbone → taskhead → u_pred
        outputs = self.forward(u_t, preprocess_first=False)

        # Compute loss for each head
        total_loss = 0

        for output, head_module in zip(outputs, self.taskhead):
            head = cast(ARTaskHead, head_module)
            # Stats are available in the aux dict, but we need them for loss
            # Extract from the last forward pass
            tokenized = self.tokenizer(u_t)
            _, aux = tokenized if isinstance(tokenized, tuple) else (tokenized, {})
            stats = aux.get("stats")

            total_loss += head.loss(output, u_t1, stats=stats)

        self.log("train_loss", total_loss, on_step=False, on_epoch=True, sync_dist=True)
        return total_loss

    def validation_step(self, batch: Tuple[Tensor, Tensor], batch_idx: int):
        """
        Validation step for autoregressive prediction.

        Args:
            batch: (u_t, u_t1) where u_t is input and u_t1 is target
            batch_idx: Batch index
        """
        u_t, u_t1 = batch

        outputs = self.forward(u_t, preprocess_first=False)

        # Compute loss for each head
        total_loss = 0
        from typing import cast

        for output, head_module in zip(outputs, self.taskhead):
            head = cast(ARTaskHead, head_module)
            # Extract stats from tokenizer
            tokenized = self.tokenizer(u_t)
            _, aux = tokenized if isinstance(tokenized, tuple) else (tokenized, {})
            stats = aux.get("stats")

            total_loss += head.loss(output, u_t1, stats=stats)

        self.log(
            "val_loss",
            total_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        return total_loss

    def configure_optimizers(self):
        """Configure optimizer. Override if custom optimizer needed."""
        if self._optimizer is not None:
            return self._optimizer
        # Default: Adam with reasonable learning rate
        return torch.optim.Adam(self.parameters(), lr=1e-4)
