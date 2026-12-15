"""
Visualization callback for VideoMAE pretraining.

Logs, every N steps, a figure per sample showing the masked-autoencoder
reconstruction of a clip for one field (default: tracer), with rows
``[Original, Masked input, Full reconstruction]`` and a few timesteps as columns.
Everything is shown in *normalized* space (the space the model predicts in), to
match the logged reconstruction loss.  Figures are logged to MLflow.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger


class VideoMAEVisualizationCallback(Callback):
    """Visualize VideoMAE tube-masked reconstruction during training.

    Args:
        log_every_n_steps: How frequently (in global steps) to log.
        num_samples: Number of clips from a validation batch to visualize.
        patch_size: Spatial patch size (must match the backbone / preprocess).
        t_patch_size: Temporal tubelet size (must match the backbone / preprocess).
        channel: Which field channel to render (0=pressure, 1=tracer, 2=vx, 3=vy).
        channel_name: Label for the chosen channel (used in titles / filenames).
        num_frames: Number of timesteps to display as columns.
        cmap: Matplotlib colormap.
    """

    def __init__(
        self,
        log_every_n_steps: int = 2000,
        num_samples: int = 1,
        patch_size: int = 16,
        t_patch_size: int = 1,
        channel: int = 1,
        channel_name: str = "tracer",
        num_frames: int = 6,
        cmap: str = "RdBu_r",
    ):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.t_patch_size = t_patch_size
        self.channel = channel
        self.channel_name = channel_name
        self.num_frames = num_frames
        self.cmap = cmap

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step % self.log_every_n_steps != 0:
            return
        # Only log from the main process to avoid duplicate figures under DDP.
        if trainer.global_rank != 0:
            return

        val_dataloaders = trainer.val_dataloaders
        if not isinstance(val_dataloaders, list):
            val_dataloaders = [val_dataloaders]
        if not val_dataloaders or val_dataloaders[0] is None:
            return

        for dataset_idx, val_dataloader in enumerate(val_dataloaders):
            batch = next(iter(val_dataloader))
            clip = batch["clip"].to(pl_module.device)

            n = min(self.num_samples, clip.shape[0])
            clip_subset = clip[:n]

            was_training = pl_module.training
            pl_module.eval()
            with torch.no_grad():
                # Mirror the Task forward pipeline (preprocess_first=True).
                preprocessed, aux = pl_module.preprocess(clip_subset)
                tokenized, aux_tok = pl_module.tokenizer(preprocessed, **aux)
                latents, aux_latent = pl_module.backbone(tokenized, **aux_tok)
                pred_masked, _ = pl_module.taskhead[0](latents, **aux_latent)
            pl_module.train(was_training)

            clip_norm = aux["clip"]  # (n, C, T, H, W), normalized
            idx_decode = aux["idx_decode"]  # (n, n_masked)

            # With norm_pix_loss the prediction lives in per-patch-normalized
            # space, not the same (global z-scored) space as the GT rows. Invert
            # it below with the GT patch stats so all three rows share one space.
            norm_pix = getattr(pl_module.taskhead[0], "norm_pix_loss", False)

            for i in range(n):
                fig = self._create_figure(
                    clip_norm[i],
                    idx_decode[i],
                    pred_masked[i],
                    trainer.global_step,
                    norm_pix=norm_pix,
                )
                for logger in trainer.loggers:
                    if isinstance(logger, CSVLogger):
                        continue
                    if isinstance(logger, MLFlowLogger):
                        logger.experiment.log_figure(
                            logger.run_id,
                            fig,
                            f"videomae_{self.channel_name}_ds{dataset_idx}"
                            f"_sample{i}_step_{trainer.global_step:06d}.png",
                        )
                plt.close(fig)

    def _reconstruct(
        self,
        clip: torch.Tensor,
        idx_decode: torch.Tensor,
        pred: torch.Tensor,
        norm_pix: bool = False,
    ):
        """Build (orig, masked, full) ``(T, H, W)`` arrays for the chosen channel.

        Token order is temporal-major ``(Tg, Hg, Wg)`` with token index
        ``t' * (Hg*Wg) + h' * Wg + w'`` -- matching the backbone flatten and
        :func:`leads_foundry.utils.mae.tube_masking`.

        When ``norm_pix`` is set the head predicted per-patch-normalized values, so
        each predicted patch is mapped back into the GT's (global z-scored) space
        via ``pred * std_gt + mean_gt`` using that patch's ground-truth stats
        (matching :meth:`VideoMAEHead._normalize_target`, per channel).
        """
        C, T, H, W = clip.shape
        p, t = self.patch_size, self.t_patch_size
        Hg, Wg = H // p, W // p
        S = Hg * Wg

        orig = clip[self.channel].detach().cpu().numpy()  # (T, H, W)
        masked = orig.copy()
        full = orig.copy()
        mask_val = float(orig.mean())

        # (n_masked, C, t, p, p) -- internal order set by video_patchify.
        pred = pred.detach().reshape(-1, C, t, p, p).cpu().numpy()

        for k, tok in enumerate(idx_decode.cpu().numpy()):
            tok = int(tok)
            tp, rem = tok // S, tok % S
            hp, wp = rem // Wg, rem % Wg
            f0, r0, c0 = tp * t, hp * p, wp * p
            masked[f0 : f0 + t, r0 : r0 + p, c0 : c0 + p] = mask_val

            patch_pred = pred[k, self.channel]
            if norm_pix:
                # Undo per-patch normalization with the GT patch's stats for this
                # channel (population var + 1e-6, matching _normalize_target).
                gt_patch = orig[f0 : f0 + t, r0 : r0 + p, c0 : c0 + p]
                mu = gt_patch.mean()
                sd = np.sqrt(gt_patch.var() + 1e-6)
                patch_pred = patch_pred * sd + mu
            full[f0 : f0 + t, r0 : r0 + p, c0 : c0 + p] = patch_pred

        return orig, masked, full

    def _create_figure(self, clip, idx_decode, pred, step: int, norm_pix: bool = False):
        orig, masked, full = self._reconstruct(clip, idx_decode, pred, norm_pix)
        T = orig.shape[0]
        frames = np.linspace(0, T - 1, min(self.num_frames, T), dtype=int)

        vabs = np.percentile(np.abs(orig), 99) + 1e-8
        vmin, vmax = -vabs, vabs

        rows = [("Original", orig), ("Masked", masked), ("Reconstruction", full)]
        fig, axes = plt.subplots(
            len(rows), len(frames), figsize=(2.6 * len(frames), 2.6 * len(rows))
        )
        axes = np.atleast_2d(axes)

        for r, (label, arr) in enumerate(rows):
            for c, f in enumerate(frames):
                ax = axes[r, c]
                im = ax.imshow(
                    arr[f], cmap=self.cmap, vmin=vmin, vmax=vmax, origin="lower"
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"t={f}", fontsize=9)
                if c == 0:
                    ax.set_ylabel(label, fontsize=10)
            fig.colorbar(im, ax=axes[r, -1], fraction=0.046, pad=0.04)

        fig.suptitle(
            f"VideoMAE reconstruction ({self.channel_name}, normalized) — step {step}",
            fontsize=12,
        )
        plt.tight_layout()
        return fig
