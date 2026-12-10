"""One 5x5 figure per M: rows are N, columns are training step, each cell showing the
run's plotPred_epoch_{step}.png artifact."""

import re
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import mlflow
import numpy as np

STEPS = [ 0, 1, 2, 3, 4]
maxepoch = [4999,526,53]
N_VALUES = [0, 10, 100, 1000, 10000]
TRACKING_URI = "./mlruns"              # e.g. "http://localhost:5000"; None = default (env var or ./mlruns)
OUTPUT_PREFIX = "predictions"    # saves {prefix}_M{M}.png; None to skip saving

NAME_PATTERN = re.compile(r"finetune_(\d+)_(\d+)")


def load_artifact_image(artifact_uri, exp_name, step, m):
    # artifact_uri points at the run's artifacts/ folder, e.g.
    # file:///.../mlruns/168080651110334877/f279da595ab74204886a6e50e6e21af1/artifacts
    ind = round(int(np.linspace(0,maxepoch[m],5)[step]))
    print(ind,m)
    uri = f"{artifact_uri}/plotDS_epoch_{ind:04d}.png"
    try:
        path = mlflow.artifacts.download_artifacts(artifact_uri=uri)
    except Exception as e:
        print(f"missing plotDS_epoch_{step:04d}.png in {exp_name!r}: {e}", file=sys.stderr)
        return None
    return mpimg.imread(path)


if TRACKING_URI:
    mlflow.set_tracking_uri(TRACKING_URI)
client = mlflow.MlflowClient()

# artifact_uris[(N, M)] = artifact root of the single run in experiment finetune_{N}_{M}
artifact_uris = {}
for exp in client.search_experiments():
    match = NAME_PATTERN.fullmatch(exp.name)
    if not match:
        continue
    runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=1)
    if not runs:
        print(f"skipping {exp.name!r}: no runs", file=sys.stderr)
        continue
    artifact_uris[(int(match.group(1)), int(match.group(2)))] = runs[0].info.artifact_uri

if not artifact_uris:
    sys.exit("no finetune_N_M experiments found")

m_values = sorted({m for _, m in artifact_uris})

figs = {}
for im,m in enumerate(m_values):
    fig, axes = plt.subplots(
        len(N_VALUES), len(STEPS), figsize=(3 * len(STEPS), 3 * len(N_VALUES))
    )
    for row, n in enumerate(N_VALUES):
        for col, step in enumerate(STEPS):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"step={step*2500}")
            if col == 0:
                ax.set_ylabel(f"N={n} (pretrain data)")
            artifact_uri = artifact_uris.get((n, m))
            if artifact_uri is None:
                print(f"missing experiment finetune_{n}_{m}", file=sys.stderr)
                continue
            img = load_artifact_image(artifact_uri, f"finetune_{n}_{m}", step, im)
            if img is not None:
                ax.imshow(img)
    fig.suptitle(f"M={m} (finetune data)")
    fig.tight_layout()
    figs[m] = fig

if OUTPUT_PREFIX:
    for m, fig in figs.items():
        path = f"{OUTPUT_PREFIX}_M{m}.png"
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
plt.show()

