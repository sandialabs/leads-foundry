"""
Phase-3 training curves for the paper: validation relative-L2 error vs step
for the key arms of the ablation (Table in experiments.tex).

Run with
    python plot_phase3_curves.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

LOGS = Path("logs")
OUT = Path("images/phase3_curves_cnn_decoder")

# label -> (csv dir, color, linestyle)
ARMS = {
    "energy (full 3-phase)": ("allen_cahn_physics/ft_physics_cnn_decoder", "C2", "-"),
    "dual-norm (full 3-phase)": (
        "allen_cahn_dualnorm/ft_dualnorm_cnn_decoder",
        "C0",
        "-",
    ),
    # "strong-form (full 3-phase)":  ("allen_cahn_dualnorm/ft_residual", "C3", "-"),
    "energy (no pretrain, no ft)": (
        "allen_cahn_physics/ft_physics_nopretrain_10_seed42_cnn_decoder",
        "C4",
        "--",
    ),
    "energy (pretrain only, no ft)": (
        "allen_cahn_physics/ft_physics_nofinetune_10_pretrained_10_seed42_cnn_decoder",
        "C5",
        "--",
    ),
}


def val_curve(run_dir):
    df = pd.read_csv(LOGS / run_dir / "metrics.csv")
    s = df[["step", "val/rel_l2_error"]].dropna()
    return s["step"].to_numpy(), s["val/rel_l2_error"].to_numpy()


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)

    for label, (run_dir, color, ls) in ARMS.items():
        x, y = val_curve(run_dir)
        ax.plot(x, y, label=label, color=color, linestyle=ls, linewidth=1.8)

    ax.set_xlabel("Phase-3 step", fontsize=11)
    ax.set_ylabel(r"Validation relative-$L^2$ error", fontsize=11)
    ax.set_yscale("log")
    ax.tick_params(labelsize=9)
    ax.legend(fontsize=8, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.2)

    fig.savefig(f"{OUT}.pdf")
    fig.savefig(f"{OUT}.png", dpi=200)
    print(f"Saved {OUT}.{{pdf,png}}")
