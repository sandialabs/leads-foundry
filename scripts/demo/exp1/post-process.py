import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def extract_final_losses(
    root: Path,
    run_regex: str,
    log_pattern: str = "*.csv",
    train_col: str | None = "train_loss",
    val_col: str = "val_loss",
) -> pd.DataFrame:
    """
    Generic extractor for final metrics.

    If train_col is None, only val_loss is extracted.
    """
    run_re = re.compile(run_regex)
    records = []

    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue

        m = run_re.match(run_dir.name)
        if m is None:
            continue

        finetune_n = int(m.group(1))
        pretrain_n = int(m.group(2))

        log_files = list(run_dir.glob(log_pattern))
        if not log_files:
            continue

        df = pd.read_csv(log_files[0]).replace("", np.nan)

        record = {
            "finetune": finetune_n,
            "pretrain": pretrain_n,
        }

        if train_col is not None and train_col in df:
            record["train_loss"] = df[train_col].dropna().min()

        if val_col in df:
            record["val_loss"] = df[val_col].dropna().min()

        records.append(record)

    return pd.DataFrame.from_records(records)


def make_grid(df: pd.DataFrame, value_col: str):
    return (
        df.pivot(index="finetune", columns="pretrain", values=value_col)
        .sort_index()
        .sort_index(axis=1)
    )


def plot_heatmap(grid, title, cmap="jet"):
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(grid.values, cmap=cmap)

    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels(grid.columns)
    ax.set_yticks(range(len(grid.index)))
    ax.set_yticklabels(grid.index)

    ax.set_xlabel("Pretraining samples (x10000)")
    ax.set_ylabel("Finetuning samples (x10000)")
    ax.set_title(title)

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            val = grid.values[i, j]
            if np.isnan(val):
                continue

            ax.text(
                j,
                i,
                f"{val:.3f}",
                ha="center",
                va="center",
                color="white",
                fontsize=8,
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor="black",
                    edgecolor="none",
                    alpha=0.6,
                ),
            )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(f"{title}.png")
    plt.close(fig)


if __name__ == "__main__":
    RUN_REGEX = r"finetune_(\d+)_pretrained_(\d+)"

    # =========================
    # TRAIN / VAL (in-domain)
    # =========================
    TRAIN_ROOT = Path("logs/allen_cahn")

    trainval_df = extract_final_losses(
        root=TRAIN_ROOT,
        run_regex=RUN_REGEX,
        log_pattern="*.csv",
        train_col="train_loss",
        val_col="val_loss",
    )

    train_grid = make_grid(trainval_df, "train_loss")
    # val_grid = make_grid(trainval_df, "val_loss")

    plot_heatmap(train_grid, "Final Train Loss")
    # plot_heatmap(val_grid, "Final Validation Loss")

    # =========================
    # TEST OOD
    # =========================
    TEST_ROOT = Path("logs/test_ood")

    test_df = extract_final_losses(
        root=TEST_ROOT,
        run_regex=RUN_REGEX,
        log_pattern="metrics.csv",
        train_col=None,  # no train loss
        val_col="val_loss",
    )

    test_grid = make_grid(test_df, "val_loss")

    plot_heatmap(test_grid, "Final Test OOD Loss")

    print("Train grid:\n", train_grid)
    # print("\nVal grid:\n", val_grid)
    print("\nTest OOD grid:\n", test_grid)

