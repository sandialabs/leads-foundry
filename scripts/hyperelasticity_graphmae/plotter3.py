"""1x2 log-log figure for the pretrain_{N} experiments: training loss | validation loss,
one curve per N."""

import sys

import matplotlib.pyplot as plt
import mlflow

N_VALUES = [10, 100, 1000, 10000]
TRAIN_METRIC = "train_loss"    # metric names as logged in your runs
VAL_METRIC = "val_masked_mse"
TRACKING_URI = None            # e.g. "http://localhost:5000"; None = default (env var or ./mlruns)
OUTPUT = "pretrain_losses.png" # set to None to skip saving


def fetch_curve(client, run_id, name, metric):
    """Return (steps, values) for the run, or None if the metric is absent."""
    history = client.get_metric_history(run_id, metric)
    if not history:
        print(f"skipping {name!r}: no metric {metric!r}", file=sys.stderr)
        return None
    history.sort(key=lambda m: m.step)
    return [m.step for m in history], [m.value for m in history]


if TRACKING_URI:
    mlflow.set_tracking_uri(TRACKING_URI)
client = mlflow.MlflowClient()

# run_ids[N] = run_id of the single run in experiment pretrain_{N}
run_ids = {}
for n in N_VALUES:
    exp = client.get_experiment_by_name(f"pretrain_{n}")
    if exp is None:
        print(f"missing experiment pretrain_{n}", file=sys.stderr)
        continue
    runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=1)
    if not runs:
        print(f"skipping pretrain_{n!r}: no runs", file=sys.stderr)
        continue
    run_ids[n] = runs[0].info.run_id

if not run_ids:
    sys.exit("no pretrain_N experiments found")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, metric, title in zip(axes, (TRAIN_METRIC, VAL_METRIC), ("Training loss", "Validation loss")):
    for i, n in enumerate(N_VALUES):
        if n not in run_ids:
            continue
        curve = fetch_curve(client, run_ids[n], f"pretrain_{n}", metric)
        if curve is None:
            continue
        steps, values = curve
        ax.plot(steps, values, color=f"C{i}", label=f"N={n}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Step")
axes[0].set_ylabel("Loss")
axes[0].legend()
fig.suptitle("Pretraining")

fig.tight_layout()
if OUTPUT:
    fig.savefig(OUTPUT, dpi=150)
    print(f"saved {OUTPUT}")
plt.show()

