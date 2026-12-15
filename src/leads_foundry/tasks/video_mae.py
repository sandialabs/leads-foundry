"""
VideoMAE pretraining: tube-masked spatiotemporal masked autoencoding.

Mirrors the 2D MAE pipeline in ``tasks/mae_model.py`` (Preprocess / Head / Task)
but operates on ``(B, C, T, H, W)`` clips with a 3D tubelet tokenization.

Pipeline (preprocess_first=True):
    clip -> VideoMAEPreprocess (normalize + tube mask)
         -> VideoViTBackbone
         -> VideoMAEHead (reconstruct masked tubelets)
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from lightly.models import utils as lightly_utils
from timm.models.vision_transformer import Block

from leads_foundry import Backbone, Normalizer, Task, TaskHead, TaskPreprocess, Tokenizer
from leads_foundry.utils.mae import tube_masking, uniform_masking
from leads_foundry.utils.normalizer import REVin
from leads_foundry.utils.patch_jitter import PeriodicPatchJitterer


def video_patchify(clip: torch.Tensor, t_patch: int, patch: int) -> torch.Tensor:
    """``(B, C, T, H, W)`` -> ``(B, N, C * t_patch * patch * patch)``.

    Token order is temporal-major ``(Tg, Hg, Wg)`` to match the Conv3d flatten in
    :class:`VideoViTBackbone` and the tube-mask index ordering.
    """
    B, C, T, H, W = clip.shape
    Tg, Hg, Wg = T // t_patch, H // patch, W // patch
    x = clip.reshape(B, C, Tg, t_patch, Hg, patch, Wg, patch)
    # -> (B, Tg, Hg, Wg, C, t_patch, patch, patch)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    return x.reshape(B, Tg * Hg * Wg, C * t_patch * patch * patch)


class VideoMAEPreprocess(TaskPreprocess):
    """Normalization followed by VideoMAE tube masking.

    ``normalizer`` defaults to :class:`REVin` (per-instance, per-frame). Pass a
    :class:`~leads_foundry.utils.normalizer.StaticFieldNormalizer` for fixed
    per-channel z-scoring instead.
    """

    def __init__(
        self,
        patch_size: int = 16,
        t_patch_size: int = 1,
        mask_ratio: float = 0.9,
        mask_type: str = "tube",
        normalizer: Optional[Normalizer] = None,
        jitter: bool = False,
    ):
        """
        Args:
            mask_type: ``"tube"`` (same spatial positions masked across all time steps,
                VideoMAE default) or ``"uniform"`` (each token independently sampled).
            jitter: Enable periodic patch jittering (Walrus arXiv 2511.15684).
        """
        if mask_type not in ("tube", "uniform"):
            raise ValueError(
                f"mask_type must be 'tube' or 'uniform', got {mask_type!r}"
            )
        super().__init__()
        self.patch_size = patch_size
        self.t_patch_size = t_patch_size
        self.mask_ratio = mask_ratio
        self.mask_type = mask_type
        self.normalizer = normalizer if normalizer is not None else REVin()
        self.jitterer = PeriodicPatchJitterer(patch_size, jitter_patches=jitter)

    def forward(
        self, clip: torch.Tensor, **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        assert clip.ndim == 5, f"expected (B, C, T, H, W), got {tuple(clip.shape)}"
        B, C, T, H, W = clip.shape

        # Jitter before normalization and masking; target is derived from the same jittered
        # clip object stored in kwargs, so no unjitter is needed (loss is in jittered space).
        clip, _ = self.jitterer(clip)

        clip, norm_stats = self.normalizer(clip)

        Tg = T // self.t_patch_size
        num_spatial = (H // self.patch_size) * (W // self.patch_size)

        mask_fn = tube_masking if self.mask_type == "tube" else uniform_masking
        idx_encode, idx_decode = mask_fn(
            num_temporal=Tg,
            num_spatial=num_spatial,
            mask_ratio=self.mask_ratio,
            batch_size=B,
            device=clip.device,
        )

        return clip, {
            "clip": clip,
            "idx_encode": idx_encode,
            "idx_decode": idx_decode,
            **norm_stats,
            **kwargs,
        }


class VideoMAEHead(TaskHead):
    """Lightweight transformer decoder that reconstructs masked tubelets.

    Follows the 2D ``MAEHead`` pattern: embed visible encoder tokens, scatter them
    back into a full sequence padded with a learned mask token, decode, and predict
    pixel values for the masked tubelets only.
    """

    def __init__(
        self,
        num_tokens: int,
        in_chans: int = 4,
        patch_size: int = 16,
        t_patch_size: int = 1,
        embed_dim: int = 768,
        decoder_dim: int = 512,
        decoder_depth: int = 4,
        decoder_heads: int = 16,
        loss_type: str = "l2",
        norm_pix_loss: bool = False,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.t_patch_size = t_patch_size
        self.patch_dim = in_chans * t_patch_size * patch_size * patch_size
        self.norm_pix_loss = norm_pix_loss

        self.decoder_embed = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_tokens, decoder_dim))

        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    dim=decoder_dim,
                    num_heads=decoder_heads,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        self.pred = nn.Linear(decoder_dim, self.patch_dim)

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)

        self.criterion = (
            nn.SmoothL1Loss() if loss_type.lower() == "l1" else nn.MSELoss()
        )

    def forward(
        self, latent: torch.Tensor, **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        idx_encode = kwargs["idx_encode"]
        idx_decode = kwargs["idx_decode"]
        clip = kwargs["clip"]

        # TODO: understand this a bit more
        B = latent.shape[0]
        x_vis = self.decoder_embed(latent)  # (B, n_visible, dec)

        # Full sequence of mask tokens, then scatter visible tokens into place.
        full = self.mask_token.expand(B, self.num_tokens, -1).clone()
        full = lightly_utils.set_at_index(full, idx_encode, x_vis.type_as(full))

        x = full + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        pred = self.pred(x)  # (B, N, patch_dim)

        # Predictions and targets for masked tubelets only.
        pred_masked = lightly_utils.get_at_index(pred, idx_decode)
        target = video_patchify(clip, self.t_patch_size, self.patch_size)
        target_masked = lightly_utils.get_at_index(target, idx_decode)

        if self.norm_pix_loss:
            target_masked = self._normalize_target(target_masked)

        return pred_masked, target_masked

    def _normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        """Per-patch, per-channel standardization of the reconstruction target.

        Each patch token's ``(C * t_patch * patch * patch)`` vector is split into
        its ``C`` channel blocks and z-scored by that block's own mean/std -- the
        ``norm_pix_loss`` trick from MAE (He et al., 2021, arXiv:2111.06377),
        applied *per channel* because the physical fields differ wildly in
        magnitude. Removing each patch's mean/scale forces the decoder to predict
        local structure (peaks/troughs) rather than the field mean.

        The per-patch mean/std are recoverable at viz time from the ground-truth
        patch, so :class:`VideoMAEVisualizationCallback` can invert this for
        plotting (see its ``norm_pix`` path).

        Args:
            target: ``(B, n_masked, patch_dim)`` un-normalized target patches.

        Returns:
            Same shape, per-channel standardized within each patch.
        """
        B, N, _ = target.shape
        per_chan = self.t_patch_size * self.patch_size * self.patch_size
        t = target.reshape(B, N, self.in_chans, per_chan)
        mean = t.mean(dim=-1, keepdim=True)
        var = t.var(dim=-1, keepdim=True, unbiased=False)
        t = (t - mean) / torch.sqrt(var + 1e-6)
        return t.reshape(B, N, self.patch_dim)

    def loss(self, output: Tuple[torch.Tensor, torch.Tensor], _: Any) -> torch.Tensor:
        pred, target = output
        return self.criterion(pred, target)


class VideoMAETask(Task):
    """LightningModule for VideoMAE pretraining on clips."""

    def __init__(
        self,
        backbone: Backbone,
        taskhead: Union[TaskHead, List[TaskHead]],
        tokenizer: Optional[Tokenizer] = None,
        preprocess: Optional[Union[TaskPreprocess, List[TaskPreprocess]]] = None,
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
        self.optimizer = optimizer

    def _step(self, batch: dict) -> torch.Tensor:
        clip = batch["clip"]
        outputs = self.forward(clip)
        total_loss = 0
        for output, head in zip(outputs, self.taskhead):
            total_loss += head.loss(output, None)  # type: ignore[arg-type]
        return total_loss

    def training_step(self, batch: dict, batch_idx: int):
        loss = self._step(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    # dataloader_idx is required (with a default, so single-loader configs are
    # unaffected) for the per-family validation loaders of
    # MixedSteadyState3DDataModule. Lightning appends "/dataloader_idx_k" to the
    # logged key only when there is more than one, so "val_loss" is unchanged for
    # every other config.
    def validation_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0):
        loss = self._step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        return loss
