"""
Autoregressive (single next-frame) finetuning for shear_flow.

Given a context window of ``k`` frames, predict frame ``k+1``.  The encoder is the
pretrained :class:`VideoViTBackbone` (loaded via the ``LoadBackbone`` callback);
only the embedding/blocks are reused -- a fresh :class:`VideoARHead` decodes the
spatial tokens of the *last* temporal slice into the next frame.

Normalization uses the same static per-channel stats as pretraining, applied to
both the context and the target so the loss is computed in normalized space.
"""

from typing import List, Optional, Union

import torch
import torch.nn as nn

from leads_foundry import Backbone, Normalizer, Task, TaskHead, TaskPreprocess, Tokenizer
from leads_foundry.utils.patch_jitter import PeriodicPatchJitterer


class VideoARHeadBase(TaskHead):
    """Shared loss handling for the AR heads.

    ``loss_type``: "l1" -> SmoothL1, "rel_l2" -> per-sample relative L2 (see
    loss()), anything else -> plain MSE.
    """

    def __init__(self, loss_type: str = "l2"):
        super().__init__()
        self.loss_type = loss_type.lower()
        if self.loss_type == "l1":
            self.criterion = nn.SmoothL1Loss()
        elif self.loss_type in ("rel_l2", "rel-l2", "relative_l2"):
            self.criterion = None  # handled in loss()
        else:
            self.criterion = nn.MSELoss()

    @staticmethod
    def _last_slice_tokens(latent: torch.Tensor, kwargs: dict) -> torch.Tensor:
        """Spatial tokens of the final temporal slice -> (B, Hg*Wg, D)."""
        Tg, Hg, Wg = kwargs["Tg"], kwargs["Hg"], kwargs["Wg"]
        B = latent.shape[0]
        # Tokens are temporal-major (Tg, Hg, Wg); take the last temporal slice.
        return latent.reshape(B, Tg, Hg * Wg, -1)[:, -1]

    def loss(self, pred: torch.Tensor, target: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.criterion is not None:
            return self.criterion(pred, target)
        # Relative L2: per-sample ‖pred - target‖ / ‖target‖, averaged over the
        # batch. Scale-invariant per sample and aligned with The Well's VRMSE eval;
        # eps guards against near-zero-norm targets.
        B = pred.shape[0]
        p = pred.reshape(B, -1)
        t = target.reshape(B, -1)
        num = torch.linalg.vector_norm(p - t, dim=1)
        den = torch.linalg.vector_norm(t, dim=1)
        return (num / (den + 1e-8)).mean()


class VideoARHead(VideoARHeadBase):
    """Decode encoder tokens into the next frame ``(B, C, H, W)``.

    Uses the spatial tokens of the final temporal slice and projects each back to a
    ``patch x patch`` block, then un-patchifies to a full frame.
    """

    def __init__(
        self,
        in_chans: int = 4,
        patch_size: int = 16,
        embed_dim: int = 768,
        hidden_dim: Optional[int] = None,
        loss_type: str = "l2",
    ):
        super().__init__(loss_type)
        self.in_chans = in_chans
        self.patch_size = patch_size
        hidden_dim = hidden_dim or embed_dim * 2

        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_chans * patch_size * patch_size),
        )

    def forward(self, latent: torch.Tensor, **kwargs) -> torch.Tensor:
        Hg, Wg = kwargs["Hg"], kwargs["Wg"]
        p, C = self.patch_size, self.in_chans
        tokens = self._last_slice_tokens(latent, kwargs)  # (B, Hg*Wg, D)
        B = tokens.shape[0]

        pred = self.head(tokens)  # (B, Hg*Wg, C*p*p)
        # Un-patchify -> (B, C, Hg*p, Wg*p)
        pred = pred.reshape(B, Hg, Wg, C, p, p)
        pred = pred.permute(0, 3, 1, 4, 2, 5).contiguous()
        pred = pred.reshape(B, C, Hg * p, Wg * p)
        return pred


class VideoARConvHead(VideoARHeadBase):
    """Convolutional decoder head that predicts the next-frame *delta*.

    Reshapes the spatial tokens of the final temporal slice into a (D, Hg, Wg)
    feature map and upsamples x patch_size with stacked transposed convolutions
    (Walrus-style transposed hMLP). Every stage has kernel == stride, so there is
    no uneven-overlap checkerboard (distill.pub/2016/deconv-checkerboard); a final
    3x3 stride-1 conv mixes across patch boundaries, which the stacked k==s stages
    alone never do. Circular padding matches the periodic BCs; residual aliasing
    from the strided stages is handled by patch jitter, not the architecture.

    With ``predict_delta`` the head outputs
    ``pred = last_frame + delta_std * decoder(tokens)`` where ``last_frame`` is the
    final context frame in the head's input space (routed through backbone aux by
    VideoARTask) and ``delta_std`` is the per-channel RMS of the one-step delta in
    normalized space. The final conv is zero-initialized so training starts from
    persistence (pred == last frame).

    Args:
        in_chans: Output field channels.
        patch_size: Total upsampling factor; must factor into 4s and 2s (4..64).
        embed_dim: Token dimension from the backbone.
        delta_std: Per-channel RMS of (u_{t+1} - u_t) in normalized space. The
            decoder's raw output is multiplied by this, so it can learn O(1)
            values. Defaults to 1 (no scaling).
        predict_delta: When False, the head predicts the full frame directly
            (no last_frame needed) — for ablation.
        loss_type: See VideoARHeadBase.
    """

    def __init__(
        self,
        in_chans: int = 4,
        patch_size: int = 16,
        embed_dim: int = 384,
        delta_std: Optional[List[float]] = None,
        predict_delta: bool = True,
        loss_type: str = "rel_l2",
    ):
        super().__init__(loss_type)
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.predict_delta = predict_delta

        # Factor patch_size into upsampling stages: 16 -> [4, 2, 2], 8 -> [4, 2].
        strides = []
        remaining = patch_size
        while remaining > 1:
            s = 4 if remaining % 4 == 0 else 2
            assert remaining % s == 0, f"patch_size {patch_size} must be a power of 2"
            strides.append(s)
            remaining //= s

        layers = []
        ch = embed_dim
        for i, s in enumerate(strides):
            out_ch = max(ch // 2, 32)
            layers.append(nn.ConvTranspose2d(ch, out_ch, kernel_size=s, stride=s))
            if i < len(strides) - 1:
                layers.append(nn.GroupNorm(16 if out_ch % 16 == 0 else 1, out_ch))
            layers.append(nn.GELU())
            ch = out_ch
        # Cross-patch mixing stage; circular padding for the periodic domain.
        mixing = nn.Conv2d(
            ch, in_chans, kernel_size=3, padding=1, padding_mode="circular"
        )
        nn.init.zeros_(mixing.weight)
        nn.init.zeros_(mixing.bias)
        layers.append(mixing)
        self.decoder = nn.Sequential(*layers)

        delta_std = delta_std if delta_std is not None else [1.0] * in_chans
        assert len(delta_std) == in_chans
        self.register_buffer(
            "delta_std", torch.tensor(delta_std).reshape(1, in_chans, 1, 1)
        )

    def forward(self, latent: torch.Tensor, **kwargs) -> torch.Tensor:
        Hg, Wg = kwargs["Hg"], kwargs["Wg"]
        tokens = self._last_slice_tokens(latent, kwargs)  # (B, Hg*Wg, D)
        fmap = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, Hg, Wg)
        out = self.decoder(fmap)  # (B, C, Hg*p, Wg*p)
        if not self.predict_delta:
            return out
        last_frame = kwargs.get("last_frame")
        if last_frame is None:
            raise ValueError(
                "VideoARConvHead(predict_delta=True) needs the last context frame; "
                "pass last_frame=<(B, C, H, W) in the same (normalized/jittered) "
                "space as the backbone input> through the backbone kwargs"
            )
        return last_frame + self.delta_std * out


class VideoARTask(Task):
    """LightningModule for single next-frame autoregressive finetuning."""

    def __init__(
        self,
        backbone: Backbone,
        taskhead: Union[TaskHead, List[TaskHead]],
        normalizer: Normalizer,
        tokenizer: Optional[Tokenizer] = None,
        preprocess: Optional[Union[TaskPreprocess, List[TaskPreprocess]]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        jitter: bool = False,
        **kwargs,
    ):
        super().__init__(
            backbone=backbone,
            taskhead=taskhead,
            tokenizer=tokenizer,
            preprocess=preprocess,
            **kwargs,
        )
        self.normalizer = normalizer
        self.optimizer = optimizer
        # Projects (Reynolds, Schmidt) → one condition token of dim D.
        self.physics_proj = nn.Linear(2, backbone.embed_dim)
        patch_size = (
            taskhead[0].patch_size
            if isinstance(taskhead, list)
            else taskhead.patch_size
        )
        self.jitterer = PeriodicPatchJitterer(patch_size, jitter_patches=jitter)

    def _step(self, batch: dict) -> torch.Tensor:
        context, target = batch["context"], batch["target"]
        context_n, _ = self.normalizer(context)
        target_n, _ = self.normalizer(target)

        # Walrus pattern: jitter context before encoder, unjitter prediction before loss.
        # Loss is against the original non-jittered target_n.
        context_n, jitter_info = self.jitterer(context_n)

        re_sc = torch.stack([batch["reynolds"], batch["schmidt"]], dim=-1).to(
            context_n
        )  # (B, 2)
        cond_tokens = self.physics_proj(re_sc).unsqueeze(1)  # (B, 1, D)

        # last_frame rides through the backbone kwargs into every head's aux; it is
        # the *jittered* last context frame, matching the space of the head output
        # (the jitter roll is linear, so unjittering the residual sum is exact).
        latents, aux = self.backbone(
            context_n, cond_tokens=cond_tokens, last_frame=context_n[:, :, -1]
        )
        outputs = [head(latents, **aux) for head in self.taskhead]

        total_loss = 0
        vrmse = None
        for output, head in zip(outputs, self.taskhead):
            pred = self.jitterer.unjitter(output, jitter_info)
            total_loss += head.loss(pred, target_n)  # type: ignore[arg-type]
            if vrmse is None:
                vrmse = self._vrmse(pred, target_n)
        return total_loss, vrmse

    @staticmethod
    @torch.no_grad()
    def _vrmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """The Well's VRMSE: per sample/channel sqrt(MSE / Var_space(target)),
        averaged. 1.0 == predicting the spatial mean. Invariant to the static
        per-channel affine normalization, so normalized == physical space."""
        mse = ((pred - target) ** 2).mean(dim=(-2, -1))
        var = target.var(dim=(-2, -1))
        return torch.sqrt(mse / (var + 1e-12)).mean()

    def training_step(self, batch: dict, batch_idx: int):
        loss, vrmse = self._step(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train_vrmse", vrmse, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int):
        loss, vrmse = self._step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_vrmse", vrmse, on_step=False, on_epoch=True, sync_dist=True)
        return loss
