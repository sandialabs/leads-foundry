"""4x5 figure for the pretrain_{N} experiments: rows are N, columns are epoch, each cell
showing the run's plotPred_epoch_{epoch:04d}.png artifact."""

import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import mlflow

EPOCHS = [ 0, 1, 2, 3, 4]
maxepoch = [99999,9999,5263,531]
N_VALUES = [10, 100, 1000, 10000]
TRACKING_URI = "./mlruns"                   # e.g. "http://localhost:5000"; None = default (env var or ./mlruns)
OUTPUT = "pretrain_predictions.png"   # set to None to skip saving


def load_artifact_image(artifact_uri, exp_name, epoch, row):
    ind = round(int(np.linspace(0,maxepoch[row],5)[step]))
    artifact = f"plotPred_epoch_{ind:04d}.png"
    try:
        path = mlflow.artifacts.download_artifacts(artifact_uri=f"{artifact_uri}/{artifact}")
    except Exception as e:
        print(f"missing {artifact} in {exp_name!r}: {e}", file=sys.stderr)
        return None
    return mpimg.imread(path)


if TRACKING_URI:
    mlflow.set_tracking_uri(TRACKING_URI)
client = mlflow.MlflowClient()

# artifact_uris[N] = artifact root of the single run in experiment pretrain_{N}
artifact_uris = {}
for n in N_VALUES:
    exp = client.get_experiment_by_name(f"pretrain_{n}")
    if exp is None:
        print(f"missing experiment pretrain_{n}", file=sys.stderr)
        continue
    runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=1)
    if not runs:
        print(f"skipping pretrain_{n}: no runs", file=sys.stderr)
        continue
    artifact_uris[n] = runs[0].info.artifact_uri

if not artifact_uris:
    sys.exit("no pretrain_N experiments found")

fig, axes = plt.subplots(
    len(N_VALUES), len(EPOCHS), figsize=(6 * len(EPOCHS), 3 * len(N_VALUES))
)
for row, n in enumerate(N_VALUES):
    for col, epoch in enumerate(EPOCHS):
        ax = axes[row, col]
        ax.set_xticks([])
        ax.set_yticks([])
        if row == 0:
            ax.set_title(f"step={25000*epoch}")
        if col == 0:
            ax.set_ylabel(f"N={n} (pretrain data)")
        if n not in artifact_uris:
            continue
        img = load_artifact_image(artifact_uris[n], f"pretrain_{n}", epoch, row)
        if img is not None:
            ax.imshow(img)
fig.suptitle("Pretraining predictions")

fig.tight_layout()
if OUTPUT:
    fig.savefig(OUTPUT, dpi=150)
    print(f"saved {OUTPUT}")
plt.show()

