"""
Generate the five README plots from CSV logs in logs/steady_state/.

THIS IS LEGACY CODE; i showed this picture back in teh day, but the template might be useful.

"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

LOGS = Path("logs/steady_state")
IMAGES = Path("images")
SHARD_LABEL = {1: "1k", 10: "10k", 100: "100k"}


def load_val_curve(run_name: str) -> pd.Series:
    """Return a Series of val loss indexed by step, dropping NaNs."""
    csv = LOGS / run_name / "metrics.csv"
    df = pd.read_csv(csv)

    # Pretrain runs use 'val_loss'; finetune runs use 'val_loss_epoch'
    col = "val_loss" if "val_loss" in df.columns else "val_loss_epoch"
    return df[["step", col]].dropna().set_index("step")[col]


def load_final_train_loss(run_name: str) -> float:
    """Return the minimum training loss recorded for a run."""
    csv = LOGS / run_name / "metrics.csv"
    df = pd.read_csv(csv)
    col = "train_loss" if "train_loss" in df.columns else "train_loss_epoch"
    return df[col].dropna().min()


# ── Plot 1: Pretrain val loss ────────────────────────────────────────────────


def plot_pretrain_loss():
    fig, ax = plt.subplots(figsize=(7, 4))
    for shards in [1, 10, 100]:
        s = load_val_curve(f"pretrain_{shards}")
        ax.plot(s.index, s.values, label=f"{SHARD_LABEL[shards]} pretrain samples")
    ax.set_xlabel("Step")
    ax.set_ylabel("Val loss (MAE)")
    ax.set_title("MAE pretraining — validation loss")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(IMAGES / "pretrain_loss.png", dpi=150)
    plt.close(fig)
    print("Saved pretrain_loss.png")


# ── Plot 2: Finetune data ablation (fixed backbone=100, vary finetune) ───────


def plot_finetune_data():
    fig, ax = plt.subplots(figsize=(7, 4))
    for shards in [1, 10, 100]:
        s = load_val_curve(f"finetune_{shards}_pretrained_100_seed42")
        ax.plot(s.index, s.values, label=f"{SHARD_LABEL[shards]} finetune samples")
    ax.set_xlabel("Step")
    ax.set_ylabel("Val loss")
    ax.set_title("Finetuning data ablation (backbone pretrained on 100k)")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(IMAGES / "finetune_data.png", dpi=150)
    plt.close(fig)
    print("Saved finetune_data.png")


# ── Plot 3: Backbone size ablation (fixed finetune=100, vary backbone) ───────


def plot_backbone_increase():
    fig, ax = plt.subplots(figsize=(7, 4))
    for pretrained in [1, 10, 100]:
        s = load_val_curve(f"finetune_100_pretrained_{pretrained}_seed42")
        ax.plot(s.index, s.values, label=f"{SHARD_LABEL[pretrained]} pretrain samples")
    ax.set_xlabel("Step")
    ax.set_ylabel("Val loss")
    ax.set_title("Backbone size ablation (finetuned on 100k)")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(IMAGES / "backbone_increas.png", dpi=150)
    plt.close(fig)
    print("Saved backbone_increas.png")


# ── Plot 4: Final train loss heatmap ─────────────────────────────────────────


def plot_train_loss_heatmap():
    shards = [1, 10, 100]
    grid = pd.DataFrame(index=shards, columns=shards, dtype=float)
    grid.index.name = "finetune"
    grid.columns.name = "pretrain"

    for ft in shards:
        for pt in shards:
            grid.loc[ft, pt] = load_final_train_loss(
                f"finetune_{ft}_pretrained_{pt}_seed42"
            )

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(grid.values.astype(float), cmap="viridis_r")

    tick_labels = [SHARD_LABEL[s] for s in shards]
    ax.set_xticks(range(len(shards)))
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(range(len(shards)))
    ax.set_yticklabels(tick_labels)
    ax.set_xlabel("Pretrain samples")
    ax.set_ylabel("Finetune samples")
    ax.set_title("Final train loss")

    for i in range(len(shards)):
        for j in range(len(shards)):
            val = grid.values[i, j]
            ax.text(
                j,
                i,
                f"{float(val):.4f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor="black",
                    edgecolor="none",
                    alpha=0.5,
                ),
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(IMAGES / "train_loss.png", dpi=150)
    plt.close(fig)
    print("Saved train_loss.png")


# ── Plot 5: Pretrained (small data) vs no-pretrain (large data) ──────────────


def plot_comparison_pretrain():
    fig, ax = plt.subplots(figsize=(7, 4))

    s_pretrained = load_val_curve("finetune_1_pretrained_100_seed42")
    s_nopretrain = load_val_curve("finetune_nopretrained_100_seed42")

    ax.plot(
        s_pretrained.index,
        s_pretrained.values,
        label="Pretrained backbone + 1k finetune samples",
    )
    ax.plot(
        s_nopretrain.index,
        s_nopretrain.values,
        label="No pretraining + 100k finetune samples",
    )

    ax.set_xlabel("Step")
    ax.set_ylabel("Val loss")
    ax.set_title("Pretrained (1k data) vs. no pretraining (100k data)")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(IMAGES / "comparison_pretrain.png", dpi=150)
    plt.close(fig)
    print("Saved comparison_pretrain.png")


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    plot_pretrain_loss()
    plot_finetune_data()
    plot_backbone_increase()
    plot_train_loss_heatmap()
    plot_comparison_pretrain()
