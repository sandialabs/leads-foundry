"""
Visualization callback for autoregressive (single next-frame) finetuning.

Logs, every N steps, a figure for one validation sample showing
``[last context frame, true next frame, prediction, |error|]`` for a chosen field
(default: tracer), plus the relative-L2 error as a scalar metric.  Predictions are
denormalized back to physical space so the plotted fields and error are directly
interpretable.  Figures are logged to MLflow.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger


class VideoARVisualizationCallback(Callback):
    """Visualize single-next-frame AR predictions during training.

    Args:
        log_every_n_steps: How frequently (in global steps) to log.
        num_samples: Number of samples from a validation batch to visualize.
        channel: Which field channel to render (0=pressure, 1=tracer, 2=vx, 3=vy).
        channel_name: Label for the chosen channel (used in titles / filenames).
        cmap: Matplotlib colormap.
    """

    def __init__(
        self,
        log_every_n_steps: int = 2000,
        num_samples: int = 1,
        channel: int = 1,
        channel_name: str = "tracer",
        cmap: str = "RdBu_r",
    ):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.num_samples = num_samples
        self.channel = channel
        self.channel_name = channel_name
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
            context = batch["context"].to(pl_module.device)  # (B, C, k, H, W)
            target = batch["target"].to(pl_module.device)  # (B, C, H, W)

            n = min(self.num_samples, context.shape[0])
            context, target = context[:n], target[:n]

            was_training = pl_module.training
            pl_module.eval()
            with torch.no_grad():
                # Mirror VideoARTask._step (minus jitter): normalize the context,
                # run backbone + head with the physics condition token and the
                # last context frame (needed by delta-predicting heads), then
                # denormalize. The generic Task.forward passes neither, so the
                # plotted prediction would not match the training forward path.
                context_n, _ = pl_module.normalizer(context)
                re_sc = torch.stack(
                    [batch["reynolds"][:n], batch["schmidt"][:n]], dim=-1
                ).to(context_n)  # (n, 2)
                cond_tokens = pl_module.physics_proj(re_sc).unsqueeze(1)
                latents, aux = pl_module.backbone(
                    context_n,
                    cond_tokens=cond_tokens,
                    last_frame=context_n[:, :, -1],
                )
                pred_n = pl_module.taskhead[0](latents, **aux)  # (n, C, H, W)
                pred = pl_module.normalizer.denormalize(pred_n, {})
            pl_module.train(was_training)

            rel_l2_values = []
            for i in range(n):
                fig, rel_l2 = self._create_figure(
                    context[i], target[i], pred[i], trainer.global_step
                )
                rel_l2_values.append(rel_l2)
                for logger in trainer.loggers:
                    if isinstance(logger, CSVLogger):
                        continue
                    if isinstance(logger, MLFlowLogger):
                        logger.experiment.log_figure(
                            logger.run_id,
                            fig,
                            f"videoar_{self.channel_name}_ds{dataset_idx}"
                            f"_sample{i}_step_{trainer.global_step:06d}.png",
                        )
                plt.close(fig)

            # Log the mean relative-L2 error over the visualized samples.
            mean_rel_l2 = float(np.mean(rel_l2_values))
            for logger in trainer.loggers:
                if hasattr(logger, "log_metrics"):
                    logger.log_metrics(
                        {f"val/rel_l2_{self.channel_name}": mean_rel_l2},
                        step=trainer.global_step,
                    )

    def _create_figure(self, context, target, pred, step: int):
        c = self.channel
        # Last context frame, ground-truth next frame, prediction (physical space).
        last_ctx = context[c, -1].detach().cpu().numpy()  # (H, W)
        true = target[c].detach().cpu().numpy()  # (H, W)
        pred_np = pred[c].detach().cpu().numpy()  # (H, W)
        err = np.abs(pred_np - true)

        l2 = float(np.linalg.norm(pred_np - true))
        rel_l2 = l2 / (float(np.linalg.norm(true)) + 1e-10)

        # Shared color scale across context/true/prediction for visual comparison.
        vabs = np.percentile(np.abs(true), 99) + 1e-8
        vmin, vmax = -vabs, vabs

        panels = [
            ("last context frame", last_ctx, self.cmap, vmin, vmax),
            ("true next frame", true, self.cmap, vmin, vmax),
            ("prediction", pred_np, self.cmap, vmin, vmax),
            ("|error|", err, "magma", None, None),
        ]
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        for ax, (label, arr, cmap, lo, hi) in zip(axes, panels):
            im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi, origin="lower")
            ax.set_title(label, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(
            f"VideoAR next-frame ({self.channel_name}) — step {step} — "
            f"rel L2 {rel_l2:.4e}",
            fontsize=12,
            y=1.02,
        )
        plt.tight_layout()
        return fig, rel_l2
