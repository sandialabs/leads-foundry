"""
Prediction plots for volumetric (B, C, D, H, W) tasks.

:class:`~leads_foundry.callbacks.plot_callbacks.BasicPlotCallback` breaks on a
volume: it ``.squeeze()``es to ``(N, N, N)`` and hands that to ``imshow``. Only
the figure construction is dimension-specific, so this subclass overrides
``_make_figure`` and inherits the inference, metric logging and image upload
paths unchanged.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from leads_foundry.callbacks.plot_callbacks import BasicPlotCallback


class VolumePlotCallback(BasicPlotCallback):
    """Plots mid-plane slices through the predicted volume.

    One row per axis (yz, xz, xy mid-planes), with columns
    ``forcing | true | prediction | |error|``. The reported relative L2 is over
    the **whole volume**, not the displayed slices, so it stays comparable to the
    2D runs' ``rel_l2_error``.
    """

    def _make_figure(self, forcing, sol, sol_pred):
        x_np = forcing[0].detach().cpu().squeeze().numpy()
        y_pred_np = sol_pred[0].detach().cpu().squeeze().numpy()
        y_true_np = sol[0].detach().cpu().squeeze().numpy()

        assert y_true_np.ndim == 3, (
            f"VolumePlotCallback expects a 3D volume per sample, got shape "
            f"{y_true_np.shape}; use BasicPlotCallback for 2D tasks"
        )

        # Metrics over the full volume, not the slices we happen to draw.
        l2 = np.linalg.norm(y_pred_np - y_true_np)
        rel_l2 = l2 / (np.linalg.norm(y_true_np) + 1e-10)

        matplotlib.use("agg")
        fig, axs = plt.subplots(3, 4, figsize=(18, 12))
        fig.suptitle(
            f"Abs L2 error: {l2:.4e}; Relative L2 error: {rel_l2:.4e} "
            f"(volume {y_true_np.shape}, mid-plane slices)",
            fontsize=12,
            y=1.005,
        )

        # Shared colour limits across pred/true so the two are comparable.
        sol_min = min(y_pred_np.min(), y_true_np.min())
        sol_max = max(y_pred_np.max(), y_true_np.max())

        mid = [s // 2 for s in y_true_np.shape]
        planes = (
            ("yz", lambda a: a[mid[0], :, :]),
            ("xz", lambda a: a[:, mid[1], :]),
            ("xy", lambda a: a[:, :, mid[2]]),
        )

        for row, (name, take) in enumerate(planes):
            f_s, t_s, p_s = take(x_np), take(y_true_np), take(y_pred_np)
            e_s = np.abs(p_s - t_s)
            panels = (
                ("input (forcing)", f_s, None, None),
                ("true", t_s, sol_min, sol_max),
                ("prediction", p_s, sol_min, sol_max),
                ("pointwise |error|", e_s, None, None),
            )
            for col, (title, data, vmin, vmax) in enumerate(panels):
                ax = axs[row, col]
                im = ax.imshow(data, cmap="jet", vmin=vmin, vmax=vmax)
                ax.set_title(f"{title} [{name}]")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.tight_layout()
        return fig, rel_l2
