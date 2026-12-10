"""1x3 log-log plots of training and validation loss for finetune_{N}_{M} experiments,
one subplot per M."""

import re
import sys

import matplotlib.pyplot as plt
import mlflow

TRAIN_METRIC = "train_loss"    # metric names as logged in your runs
VAL_METRIC = "val_loss"
TRACKING_URI = None            # e.g. "http://localhost:5000"; None = default (env var or ./mlruns)
OUTPUT_PREFIX = "loss_curves"  # saves {prefix}_train.png and {prefix}_val.png; None to skip saving

NAME_PATTERN = re.compile(r"finetune_(\d+)_(\d+)")


def fetch_curve(client, run_id, name, metric):
    """Return (steps, values) for the run, or None if the metric is absent."""
    history = client.get_metric_history(run_id, metric)
    if not history:
        print(f"skipping {name!r}: no metric {metric!r}", file=sys.stderr)
        return None
    history.sort(key=lambda m: m.step)
    return [m.step for m in history], [m.value for m in history]


def plot_grid(curves, n_values, m_values, metric, title):
    """curves[(N, M)] = (steps, values); one subplot per M, one line per N."""
    fig, axes = plt.subplots(1, len(m_values), figsize=(5 * len(m_values), 4), sharey=True)
    for ax, m in zip(axes, m_values):
        for i, n in enumerate(n_values):
            if (n, m) not in curves:
                print(f"missing {metric} for finetune_{n}_{m}", file=sys.stderr)
                continue
            steps, values = curves[(n, m)]
            ax.plot(steps, values, color=f"C{i}", label=f"N={n} finetune data")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"M={m} finetune data")
        ax.set_xlabel("Step")
    axes[0].set_ylabel(metric)
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


if TRACKING_URI:
    mlflow.set_tracking_uri(TRACKING_URI)
client = mlflow.MlflowClient()

# {metric: {(N, M): (steps, values)}}
curves = {TRAIN_METRIC: {}, VAL_METRIC: {}}
for exp in client.search_experiments():
    match = NAME_PATTERN.fullmatch(exp.name)
    if not match:
        continue
    runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=1)
    if not runs:
        print(f"skipping {exp.name!r}: no runs", file=sys.stderr)
        continue
    key = (int(match.group(1)), int(match.group(2)))
    for metric in curves:
        curve = fetch_curve(client, runs[0].info.run_id, exp.name, metric)
        if curve:
            curves[metric][key] = curve

all_keys = set(curves[TRAIN_METRIC]) | set(curves[VAL_METRIC])
if not all_keys:
    sys.exit("no finetune_N_M experiments with loss metrics found")

n_values = sorted({n for n, _ in all_keys})
m_values = sorted({m for _, m in all_keys})

train_fig = plot_grid(curves[TRAIN_METRIC], n_values, m_values, TRAIN_METRIC, "Training loss (finetuning)")
val_fig = plot_grid(curves[VAL_METRIC], n_values, m_values, VAL_METRIC, "Validation loss (finetuning)")

if OUTPUT_PREFIX:
    for fig, suffix in ((train_fig, "train"), (val_fig, "val")):
        path = f"{OUTPUT_PREFIX}_{suffix}.png"
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
plt.show()

