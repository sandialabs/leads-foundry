"""
Slice plots of the VideoMAE reconstruction, for the 3D steady-state runs.

Separate from :mod:`leads_foundry.callbacks.video_mae_plot` for one reason:
:class:`~leads_foundry.datasets.steady_state_3d.SteadyState3DDataModule` yields only
``{"coeffs": (B, 8)}`` and builds the fields in ``on_after_batch_transfer``.
Lightning calls that hook from its own fetch loop, so a manual
``next(iter(dataloader))`` has to apply it explicitly or there is no ``"clip"``.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import MLFlowLogger


class VolumeMAEVisualizationCallback(Callback):
    """Logs Original / Masked / Reconstruction slices through the volume to MLflow.

    Args:
        log_every_n_steps: How often (in global steps) to log.
        num_samples: Volumes to draw from the validation batch.
        patch_size: Spatial patch size (must match the backbone / preprocess).
        t_patch_size: Patch size along axis 0 (== patch_size for cube patches).
        channel: Field channel to render.
        num_slices: Number of slices along axis 0, drawn as columns.
        cmap: Matplotlib colormap.
    """

    def __init__(
        self,
        log_every_n_steps: int = 2000,
        num_samples: int = 1,
        patch_size: int = 16,
        t_patch_size: int = 16,
        channel: int = 0,
        num_slices: int = 6,
        cmap: str = "RdBu_r",
    ):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.t_patch_size = t_patch_size
        self.channel = channel
        self.num_slices = num_slices
        self.cmap = cmap

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step % self.log_every_n_steps != 0:
            return
        if trainer.global_rank != 0:  # otherwise every rank uploads the same figure
            return
        loggers = [lg for lg in trainer.loggers if isinstance(lg, MLFlowLogger)]
        if not loggers:
            return

        val = trainer.val_dataloaders
        if val is None:
            return
        # MixedSteadyState3DDataModule returns one val loader per family; plot a
        # sample from each rather than only loader 0 (which silently showed just
        # the first family on mixed runs).
        loaders = val if isinstance(val, list) else [val]
        families = getattr(trainer.datamodule, "families", None)

        for li, loader in enumerate(loaders):
            if len(loaders) == 1:
                tag = ""
            elif families is not None and li < len(families):
                tag = f"_{families[li]}"
            else:
                tag = f"_loader{li}"

            vbatch = next(iter(loader))
            vbatch = {k: v.to(pl_module.device) for k, v in vbatch.items()}
            if trainer.datamodule is not None:
                vbatch = trainer.datamodule.on_after_batch_transfer(vbatch, li)
            clip = vbatch["clip"][: self.num_samples]

            was_training = pl_module.training
            pl_module.eval()
            with torch.no_grad():
                x, aux = pl_module.preprocess(clip)
                x, aux = pl_module.tokenizer(x, **aux)
                x, aux = pl_module.backbone(x, **aux)
                pred, _ = pl_module.taskhead[0](x, **aux)
            pl_module.train(was_training)

            for i in range(clip.shape[0]):
                # aux["clip"] is the normalized volume -- the space the model predicts in.
                fig = self._figure(
                    aux["clip"][i],
                    aux["idx_decode"][i],
                    pred[i],
                    trainer.global_step,
                    tag,
                )
                for logger in loggers:
                    logger.experiment.log_figure(
                        logger.run_id,
                        fig,
                        f"volumemae{tag}_sample{i}_step_{trainer.global_step:06d}.png",
                    )
                plt.close(fig)

    def _figure(self, clip, idx_decode, pred, step, tag=""):
        C, D0, D1, D2 = clip.shape
        p, t = self.patch_size, self.t_patch_size
        Hg, Wg = D1 // p, D2 // p

        orig = clip[self.channel].float().cpu().numpy()
        masked, recon = orig.copy(), orig.copy()
        pred = pred.float().reshape(-1, C, t, p, p).cpu().numpy()

        # Token index is (Tg, Hg, Wg)-major: tp * (Hg*Wg) + hp * Wg + wp.
        for k, tok in enumerate(idx_decode.cpu().numpy()):
            tp, rem = int(tok) // (Hg * Wg), int(tok) % (Hg * Wg)
            z0, r0, c0 = tp * t, (rem // Wg) * p, (rem % Wg) * p
            masked[z0 : z0 + t, r0 : r0 + p, c0 : c0 + p] = orig.mean()
            recon[z0 : z0 + t, r0 : r0 + p, c0 : c0 + p] = pred[k, self.channel]

        slices = np.linspace(0, D0 - 1, min(self.num_slices, D0)).astype(int)
        vabs = float(np.percentile(np.abs(orig), 99)) + 1e-8

        fig, axes = plt.subplots(
            3, len(slices), figsize=(2.6 * len(slices), 8), squeeze=False
        )
        for r, (label, vol) in enumerate(
            [("Original", orig), ("Masked", masked), ("Reconstruction", recon)]
        ):
            for c, s in enumerate(slices):
                ax = axes[r][c]
                ax.imshow(vol[s], cmap=self.cmap, vmin=-vabs, vmax=vabs, origin="lower")
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"x={s}", fontsize=9)
                if c == 0:
                    ax.set_ylabel(label, fontsize=10)
        # suptitle before tight_layout, or it overlaps the column titles.
        label = f" ({tag[1:]})" if tag else ""
        fig.suptitle(f"Volume MAE reconstruction{label} — step {step}")
        plt.tight_layout()
        return fig
