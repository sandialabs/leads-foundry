# Ablation studies on the steady-state dataset; this is most of the paper results now

This folder extends the `../exp1-steady-state` protocol with ablations on the
MAE pretraining and finetuning recipe for the steady-state cubic dataset:

$$-\Delta u + u^3 = f$$

with homogeneous Dirichlet BCs on $[-\pi,\pi]^2$, 128×128 grids, and WebDataset
shards generated from
`data/steady-state/steady_state_wds`.
The baseline experiment is intentionally the same as `../exp1-steady-state`:
ViT-B backbone, MAE pretraining on forcing fields, then supervised finetuning
from forcing $f$ to solution $u$.

The purpose of this folder is to ask which parts of the recipe matter, rather
than to introduce a new model family.

For some reason, I sort of abandoned ../exp1-steady-state, and all the runs
are from this folder; I think it's because we started wanting the super 
low data regime that we needed to alter the run script/older codes that 
I migrated. 

## The ablations

### 1. Mask-ratio / patch-size ablation

`run_sweep_pretrain_ablations.py` is the main ablation driver. It is modeled
after `run_sweep_pretrain_parallel.py`, but changes the pretrained backbone
configuration before launching each run.

Intended design:

1. **Pretrain** one MAE backbone for each mask-ratio / patch-size pair:
   - mask ratio ∈ {10%, 30%, 50%, 70%, 90%}
   - patch size ∈ {4, 8, 16, 32}
   - pretraining data: 1000 shards (aka 1 million for 150k iterations)
2. **Finetune** each resulting backbone on three supervised-data settings:
   - 64 samples
   - 1 shard
   - 100 shards

The script updates patch size consistently in the MAE preprocess, ViT backbone,
MAE reconstruction head, MAE visualization callback, and finetune segmentation
head. This is important: a patch-size ablation is invalid if only the backbone
patch size changes.

MJ Note: when changing patch sizes, the decoder has to change a bit as teh sequence
length starts differing. 

### 2. Learning-rate / LLRD / warmup ablation

MJ Note: this is ran, but produced no meaningful result. 

`run_lr_sweep.py` probes whether the small-data finetune behavior is dominated
by optimization choices rather than representation quality.

It focuses on the 64-sample finetune case and compares:

- scratch finetuning with a uniform learning rate
- pretrained finetuning with a uniform learning rate
- pretrained finetuning with warmup
- pretrained finetuning with layer-wise learning-rate decay (LLRD) plus warmup

This script imports the baseline pretrain/finetune helpers from
`run_sweep_pretrain_parallel.py` and writes runs under the `lr_ablation` MLflow
experiment.

### 3. Pretraining-checkpoint ablation

`run_sweep_checkpoint_finetune.py` asks how much MAE pretraining is needed before
finetuning starts to help. It finetunes from intermediate checkpoints saved by a
single pretrain run.

By default it expects checkpoints such as:

```text
logs/steady_state/pretrain_1000/checkpoints/step-step=<N>.ckpt
```

and launches finetunes for each discovered checkpoint step. Edit
`PRETRAIN_RUN_NAME`, `CHECKPOINT_STEPS`, `FINETUNE_SIZES`, and `GPUS` if the
source pretrain run or desired finetune grid differs.

## How to run

Run commands from this directory:

```bash
cd scripts/demo/ablation-studies
```

Baseline steady-state sweep:

```bash
python run_sweep_pretrain_parallel.py
```

Mask-ratio / patch-size ablation:

```bash
python run_sweep_pretrain_ablations.py
```

LR / LLRD / warmup ablation:

```bash
python run_lr_sweep.py
```

Checkpoint-step ablation:

```bash
python run_sweep_checkpoint_finetune.py
```

Plot helpers:

```bash
python plot_sample_functions.py
python plot_ood_predictions.py --split indist
python plot_ood_predictions.py --split ood
python make_plots.py
```

## Logs, MLflow, and checkpoints

Most scripts write CSV logs and checkpoints under:

```text
logs/steady_state/<run_name>/
```

and use local MLflow tracking at:

```text
mlruns/
```

The main experiment names are:

- `steady_state` for the baseline recipe
- `mr_ps_ablation` for mask-ratio / patch-size runs
- `lr_ablation` for LR / LLRD / warmup runs
- `ckpt_ablation` for checkpoint-step finetunes

To browse MLflow locally:

```bash
uv run mlflow server --backend-store-uri ./mlruns --port 5002
```

Some scripts set `mlflow.set_tracking_uri("./mlruns")`, so keep the working
directory as `scripts/demo/ablation-studies` unless you also update the paths.

## GPU notes

The GPU lists are hardcoded per script (`GPUS = [...]` or `trainer.devices` in
the YAML). Edit these before launching on a different node.

For patch size 4, the ablation script uses gradient accumulation so the effective
global batch size stays comparable while reducing the per-step microbatch size.
