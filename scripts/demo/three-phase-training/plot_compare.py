# plot_compare.py
#
# Terminal (plotext) comparison of a Deep Ritz energy phase-3 run vs a dual-norm
# ("Head A") phase-3 run: each run's own training objective, then the shared
# validation yardsticks (strong-form residual, rel-L2 error), plus a
# matched-budget table at the shorter run's latest step.
#
# Usage (from scripts/demo/three-phase-training):
#     python plot_compare.py
#     python plot_compare.py --energy logs/allen_cahn_physics/ft_physics \
#                            --dual   logs/allen_cahn_dualnorm/ft_dualnorm
import argparse

import pandas as pd
import plotext as plt

SHARED_METRICS = ["val_pde_loss_pred", "val/rel_l2_error", "val_energy_pred"]


def series(df, col):
    s = df[["step", col]].dropna()
    return s["step"].tolist(), s[col].tolist()


def at_step(df, col, s):
    ser = df[["step", col]].dropna()
    if not len(ser):
        return float("nan")
    return ser.iloc[(ser.step - s).abs().argmin()][col]


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--energy",
        default="logs/allen_cahn_physics/ft_physics_cnn_decoder",
        help="CSVLogger dir of the energy run",
    )
    p.add_argument(
        "--dual",
        default="logs/allen_cahn_dualnorm/ft_dualnorm_cnn_decoder",
        help="CSVLogger dir of the dual-norm run",
    )
    args = p.parse_args()

    en = pd.read_csv(f"{args.energy}/metrics.csv")
    du = pd.read_csv(f"{args.dual}/metrics.csv")

    # ---------- Plot A: each run's own training objective ----------
    plt.clf()
    plt.subplots(1, 2)
    plt.plot_size(110, 24)

    plt.subplot(1, 1)
    plt.theme("clear")
    x, y = series(du, "train_loss_step")
    plt.plot(x, y, label=f"dual-norm (step {int(du.step.max())})")
    plt.yscale("log")
    plt.title("Head A objective (log)")
    plt.xlabel("step")

    plt.subplot(1, 2)
    plt.theme("clear")
    x, y = series(en, "train_loss_step")
    plt.plot(x, y, label=f"energy (step {int(en.step.max())})")
    plt.hline(0.0)
    plt.title("Deep Ritz energy objective (linear)")
    plt.xlabel("step")
    plt.show()
    print()

    # ---------- Plot B: shared validation yardsticks ----------
    plt.clf()
    plt.subplots(1, 2)
    plt.plot_size(110, 24)

    plt.subplot(1, 1)
    plt.theme("clear")
    for df, name in [(en, "energy run"), (du, "dual-norm run")]:
        x, y = series(df, "val_pde_loss_pred")
        plt.plot(x, y, label=name)
    plt.yscale("log")
    plt.title("val strong-form residual (shared)")
    plt.xlabel("step")

    plt.subplot(1, 2)
    plt.theme("clear")
    for df, name in [(en, "energy run"), (du, "dual-norm run")]:
        x, y = series(df, "val/rel_l2_error")
        plt.plot(x, y, label=name)
    plt.yscale("log")
    plt.title("val rel-L2 error vs true u (shared)")
    plt.xlabel("step")
    plt.show()
    print()

    # ---------- Matched-budget table ----------
    smax = int(min(en.step.max(), du.step.max()))
    efin, dfin = int(en.step.max()), int(du.step.max())
    print(f"Matched budget (~step {smax}) and finals:")
    print(
        f"{'metric':22s} {'energy@' + str(smax):>14s} {'dual@' + str(smax):>14s} "
        f"{'energy@' + str(efin):>14s} {'dual@' + str(dfin):>14s}"
    )
    for col in SHARED_METRICS:
        print(
            f"{col:22s} {at_step(en, col, smax):14.4g} {at_step(du, col, smax):14.4g} "
            f"{at_step(en, col, efin):14.4g} {at_step(du, col, dfin):14.4g}"
        )
    print(
        f"references: val_energy_true = {at_step(en, 'val_energy_true', efin):.4g}, "
        f"val_pde_loss_true = {at_step(en, 'val_pde_loss_true', efin):.4g}, "
        f"val_dual_loss_true = {at_step(du, 'val_dual_loss_true', dfin):.4g}"
    )


if __name__ == "__main__":
    main()
