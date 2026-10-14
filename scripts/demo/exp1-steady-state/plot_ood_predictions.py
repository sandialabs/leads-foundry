"""True-vs-predicted figure for the paper: rows = samples, columns =
(true solution u, model-predicted u). Within each row the two panels share one
color scale so true and prediction are directly comparable.

Predictions come from the finetuned (phase-2) model. Use --split ood for the
held-out poly family (should be poor) or --split indist for the trigonometric
training family (sanity check: should match closely).

    python plot_ood_predictions.py --split ood
    python plot_ood_predictions.py --split indist"""

import argparse
import io
import tarfile

import matplotlib.pyplot as plt
import numpy as np
import torch

from leads_foundry.backbones.vit import ViTBackbone
from leads_foundry.tasks.cnn_segmentation import CNNSegmentationHead
from leads_foundry.tasks.mae_model import ACFinetune
from leads_foundry.utils.normalizer import IQRWithRolloff, NormalizerPreprocess

BASE = "data/steady-state/steady_state_wds"
CKPT = "logs/steady_state/finetune_100_pretrained_100_seed42/checkpoints/last.ckpt"
SAMPLE_IDX = [0, 1, 2]  # which samples to show, one per row

# split -> (shard, output basename, row label)
SPLITS = {
    "ood": (f"{BASE}/ood_poly/train/shard-000000.tar", "ood_predictions", "OOD sample"),
    "indist": (
        f"{BASE}/train/shard-000000.tar",
        "indist_predictions",
        "In-dist sample",
    ),
}


def load_sample(shard, idx=0):
    """Return (u, f) for the idx-th sample of a WebDataset shard."""
    fields = {}
    with tarfile.open(shard) as tf:
        keys_seen = []
        for m in tf:
            key, _, name = m.name.partition(".")
            if key not in keys_seen:
                keys_seen.append(key)
            if keys_seen.index(key) != idx:
                continue
            if name in ("u.npy", "f.npy"):
                fields[name] = np.load(io.BytesIO(tf.extractfile(m).read()))
            if len(fields) == 2:
                break
    return fields["u.npy"], fields["f.npy"]


def build_model():
    """ACFinetune matching steady_state_finetune.yaml / run_test.py."""
    return ACFinetune(
        preprocess_first=True,
        preprocess=NormalizerPreprocess(IQRWithRolloff()),
        taskhead=CNNSegmentationHead(
            num_features=768,
            loss_type="MSELoss",
            upsample_factor=8,
            decoder_channels=[256, 128, 64],
            residual=True,
            dropout=0.1,
        ),
        backbone=ViTBackbone(
            in_chans=1,
            img_size=128,
            patch_size=8,
            embed_dim=768,
            depth=12,
            num_heads=12,
            num_register_tokens=8,
        ),
    )


@torch.no_grad()
def predict(model, f):
    """Raw forcing (nx, ny) -> predicted solution (nx, ny). forward() normalizes."""
    x = torch.from_numpy(f).float().unsqueeze(0).unsqueeze(0)  # (1, 1, nx, ny)
    return model(x)[0].squeeze().cpu().numpy()


def panel(ax, field, vmax, title=None):
    # Signed fields: diverging map centered on zero. Data stored with axis 0 = x,
    # so transpose to put x on the horizontal axis. vmax is shared across the row.
    im = ax.imshow(
        field.T,
        origin="lower",
        extent=[-np.pi, np.pi, -np.pi, np.pi],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_xticks([-np.pi, 0, np.pi])
    ax.set_yticks([-np.pi, 0, np.pi])
    ax.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
    ax.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
    if title:
        ax.set_title(title, fontsize=11)
    return im


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, default="ood")
    args = p.parse_args()
    shard, out, row_label = SPLITS[args.split]

    model = build_model()
    ckpt = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    n = len(SAMPLE_IDX)
    fig, axes = plt.subplots(n, 2, figsize=(5.8, 2.7 * n), constrained_layout=True)
    axes = np.atleast_2d(axes)

    for row, idx in enumerate(SAMPLE_IDX):
        u_true, f = load_sample(shard, idx)
        u_pred = predict(model, f)

        # Shared scale so the two columns are directly comparable.
        vmax = float(max(np.abs(u_true).max(), np.abs(u_pred).max()))
        title_t = r"True $u$" if row == 0 else None
        title_p = r"Predicted $u$" if row == 0 else None
        panel(axes[row, 0], u_true, vmax, title=title_t)
        im = panel(axes[row, 1], u_pred, vmax, title=title_p)

        cbar = fig.colorbar(im, ax=list(axes[row, :]), shrink=0.6)
        cbar.ax.tick_params(labelsize=7)
        axes[row, 0].set_ylabel(f"{row_label} {row + 1}", fontsize=11)

    fig.savefig(f"images/{out}.pdf")
    fig.savefig(f"images/{out}.png", dpi=200)
    print(f"Saved images/{out}.{{pdf,png}}")
