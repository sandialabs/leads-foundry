"""2x2 sample-function figure for the paper: columns = (forcing f, solution u),
rows = (trigonometric train family, OOD poly-tanh family)."""

import io
import tarfile

import matplotlib.pyplot as plt
import numpy as np

BASE = "data/steady-state/steady_state_wds"
TRIG_IDX = 4  # which sample to pull from each shard
POLY_IDX = 0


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


def panel(ax, field, title=None):
    # Fields are signed: diverging map centered on zero
    vmax = np.abs(field).max()
    # Data are stored with axis 0 = x; transpose so x runs horizontally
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
    u_trig, f_trig = load_sample(f"{BASE}/train/shard-000000.tar", TRIG_IDX)
    u_poly, f_poly = load_sample(f"{BASE}/ood_poly/train/shard-000000.tar", POLY_IDX)

    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.4), constrained_layout=True)

    ims = [
        panel(axes[0, 0], f_trig, title=r"Forcing $f$"),
        panel(axes[0, 1], u_trig, title=r"Solution $u$"),
        panel(axes[1, 0], f_poly),
        panel(axes[1, 1], u_poly),
    ]
    for ax, im in zip(axes.flat, ims):
        cbar = fig.colorbar(im, ax=ax, shrink=0.6)
        cbar.ax.tick_params(labelsize=7)

    axes[0, 0].set_ylabel("Trigonometric\n(train)", fontsize=11)
    axes[1, 0].set_ylabel('"Poly"\n(OOD)', fontsize=11)

    fig.savefig("images/sample_functions.pdf")
    fig.savefig("images/sample_functions.png", dpi=200)
    print("Saved images/sample_functions.{pdf,png}")
