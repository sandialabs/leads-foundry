"""Periodic autoregressive-rollout VRMSE evaluation during AR finetuning.

Every N training steps, rolls the model out autoregressively from a fixed set of
held-out initial conditions (read directly from the shear_flow HDF5 files) and
logs time-windowed VRMSE to all loggers (MLflow, CSV). VRMSE is The Well's
variance-scaled RMSE — 1.0 means "no better than predicting the spatial mean" —
and the default windows (1-5, 6-12, 13-30) match The Well's eval protocol, so the
logged numbers are directly comparable to the published shear_flow baselines
(CNextU-Net: 2.33 on 6-12, >10 on 13-30).

Single-step val_loss barely moves once the model fits the one-step problem; this
metric is the one that tracks long-horizon rollout quality during training.
"""

import glob
from pathlib import Path
from typing import List, Sequence, Tuple

import h5py
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback


class VideoARRolloutVRMSE(Callback):
    """Log windowed autoregressive-rollout VRMSE during training.

    The rollout mirrors ``VideoARTask._step``'s forward path (normalize context,
    backbone with physics condition token + last_frame, head, denormalize) with
    the model's own predictions fed back in, plus an optional random periodic
    jitter roll per step (Walrus inference recipe; suppresses patch-grid
    artifacts). Initial conditions are deterministic (fixed files/trajectories/
    start time, fixed jitter seed) so the metric is comparable across steps and
    runs. Ground-truth windows are cached in host memory after the first read.

    Args:
        data_dir: Dataset root (same as the datamodule; expects
            ``data/<split>`` or ``<split>`` subdirectories of ``*.hdf5``).
        split: Which split to draw initial conditions from.
        log_every_n_steps: How frequently (in global steps) to evaluate.
        rollout_steps: Autoregressive horizon.
        num_files: Number of (Reynolds, Schmidt) files, evenly spaced over the
            split, to roll out from.
        trajs_per_file: Trajectories per file (0..trajs_per_file-1).
        start_t: First frame of the context window.
        jitter: Apply a random periodic roll per rollout step (fixed seed).
        windows: Inclusive 1-indexed (lo, hi) step windows to average VRMSE
            over; windows beyond rollout_steps are clamped/skipped.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "valid",
        log_every_n_steps: int = 5000,
        rollout_steps: int = 30,
        num_files: int = 4,
        trajs_per_file: int = 1,
        start_t: int = 0,
        jitter: bool = True,
        windows: Sequence[Tuple[int, int]] = ((1, 5), (6, 12), (13, 30)),
    ):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.log_every_n_steps = log_every_n_steps
        self.rollout_steps = rollout_steps
        self.num_files = num_files
        self.trajs_per_file = trajs_per_file
        self.start_t = start_t
        self.jitter = jitter
        self.windows = [
            (lo, min(hi, rollout_steps)) for lo, hi in windows if lo <= rollout_steps
        ]
        # (init_context, gt_future, reynolds, schmidt) per case; filled lazily.
        self._cases = None

    def _files(self) -> List[str]:
        for sub in (
            Path(self.data_dir) / "data" / self.split,
            Path(self.data_dir) / self.split,
        ):
            files = sorted(glob.glob(str(sub / "*.hdf5")))
            if files:
                return files
        raise FileNotFoundError(
            f"No .hdf5 files found for split '{self.split}' under {self.data_dir}"
        )

    def _load_cases(self, context_len: int):
        files = self._files()
        stride = max(1, len(files) // self.num_files)
        cases = []
        for path in files[::stride][: self.num_files]:
            with h5py.File(path, "r") as f:
                re = float(f.attrs["Reynolds"])
                sc = float(f.attrs["Schmidt"])
                t0, t1 = self.start_t, self.start_t + context_len + self.rollout_steps
                for traj in range(
                    min(self.trajs_per_file, f["t0_fields/pressure"].shape[0])
                ):
                    pressure = f["t0_fields/pressure"][traj, t0:t1]
                    tracer = f["t0_fields/tracer"][traj, t0:t1]
                    velocity = f["t1_fields/velocity"][traj, t0:t1]
                    full = torch.from_numpy(
                        np.stack(
                            [pressure, tracer, velocity[..., 0], velocity[..., 1]],
                            axis=0,
                        )
                    ).float()  # (C, k+steps, H, W)
                    cases.append(
                        (
                            full[:, :context_len],
                            full[:, context_len:].permute(
                                1, 0, 2, 3
                            ),  # (steps, C, H, W)
                            re,
                            sc,
                        )
                    )
        return cases

    @torch.no_grad()
    def _rollout(self, pl_module, init_context, re, sc, generator) -> torch.Tensor:
        """Mirror VideoARTask._step's forward path, feeding predictions back.

        Returns predicted frames (rollout_steps, C, H, W) in physical space.
        """
        device = pl_module.device
        context = init_context.to(device)  # (C, k, H, W)
        re_sc = torch.tensor([[re, sc]], device=device)
        cond_tokens = pl_module.physics_proj(re_sc).unsqueeze(1)
        patch = pl_module.taskhead[0].patch_size
        half = patch // 2
        preds = []
        for _ in range(self.rollout_steps):
            x_n, _ = pl_module.normalizer(context.unsqueeze(0))
            if self.jitter:
                s_h, s_w = (
                    int(torch.randint(-(half - 1), half, (1,), generator=generator))
                    for _ in range(2)
                )
            else:
                s_h = s_w = 0
            x_r = torch.roll(x_n, shifts=(s_h, s_w), dims=(-2, -1))
            latents, aux = pl_module.backbone(
                x_r, cond_tokens=cond_tokens, last_frame=x_r[:, :, -1]
            )
            out_n = pl_module.taskhead[0](latents, **aux)
            out_n = torch.roll(out_n, shifts=(-s_h, -s_w), dims=(-2, -1))
            next_frame = pl_module.normalizer.denormalize(out_n, {})[0]
            preds.append(next_frame)
            context = torch.cat([context[:, 1:], next_frame.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=0)  # (steps, C, H, W) on device

    @staticmethod
    def _vrmse_window(pred, gt, lo: int, hi: int) -> float:
        """Mean VRMSE over 1-indexed inclusive steps [lo, hi]."""
        p, t = pred[lo - 1 : hi], gt[lo - 1 : hi]
        mse = ((p - t) ** 2).mean(dim=(-2, -1))
        var = t.var(dim=(-2, -1))
        return torch.sqrt(mse / (var + 1e-12)).mean().item()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == 0 or step % self.log_every_n_steps != 0:
            return
        if trainer.global_rank != 0:
            return

        if self._cases is None:
            context_len = pl_module.backbone.max_Tg * pl_module.backbone.t_patch_size
            self._cases = self._load_cases(context_len)

        was_training = pl_module.training
        pl_module.eval()
        # Fixed jitter seed: same shifts every evaluation, so the metric is
        # comparable across training steps.
        generator = torch.Generator().manual_seed(0)
        per_window = {w: [] for w in self.windows}
        for init_context, gt_future, re, sc in self._cases:
            pred = self._rollout(pl_module, init_context, re, sc, generator)
            gt = gt_future.to(pred.device)
            for w in self.windows:
                per_window[w].append(self._vrmse_window(pred, gt, *w))
        pl_module.train(was_training)

        metrics = {
            f"rollout_vrmse/steps_{lo}_{hi}": float(np.mean(vals))
            for (lo, hi), vals in per_window.items()
        }
        for logger in trainer.loggers:
            if hasattr(logger, "log_metrics"):
                logger.log_metrics(metrics, step=step)
