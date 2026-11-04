# Temporal FM: VideoMAE pretraining + autoregressive finetuning

Two-phase recipe for temporal physics data on The Well `shear_flow` dataset
(32 trajectories x 200 timesteps, 256x512 grid, 4 fields:
`[pressure, tracer, vx, vy]`).

## Phase 1 — VideoMAE pretraining (self-supervised)

Tube-masked spatiotemporal masked autoencoding. The encoder is a
`VideoViTBackbone` (3D tubelet embedding + the timm transformer stack reused from
the 2D `ViTBackbone`); a lightweight `VideoMAEHead` reconstructs the masked
tubelets.

- Clip: **8 frames**, tubelet **1** (each timestep is its own token) -> token
  grid `Tg,Hg,Wg = 8,16,32` (`N = 4096` tokens), mask ratio **0.9**.
- Channels: all **4 fields**, z-scored per channel with `StaticFieldNormalizer`
  (stats from the dataset `stats.yaml`).

```bash
source <path/to/venv>/bin/activate
python -m leads_foundry.train_network fit \
    --config scripts/demo/temporal/videomae_pretrain.yaml
```

Or via the `run_pretrain.py` driver (uncomment the `run_pretraining(...)` call in
`__main__`), which names the run in both loggers so checkpoints land in a
predictable directory:

```bash
cd scripts/demo/temporal && uv run python run_pretrain.py
```

Checkpoints land in `logs/shear_flow/<run_name>/checkpoints/` (`last.ckpt`); the
driver's default `run_name` is `pretrain`.

## Phase 2 — Autoregressive finetuning (single next-frame)

Given an 8-frame context window, predict the next frame. The pretrained encoder is
loaded via the `LoadBackbone` callback; a fresh `VideoARHead` decodes the spatial
tokens of the final temporal slice into the next frame. The backbone geometry
(`clip_len: 8`) matches Phase 1 so the pretrained positional embedding loads
cleanly.

The `LoadBackbone` callback in `shear_flow_ar_finetune.yaml` already points at the
default Phase 1 run (`logs/shear_flow/pretrain/checkpoints/last.ckpt`).

The easiest path is the `run_pretrain.py` driver, which names the run consistently
across both loggers and wires the `LoadBackbone` path for you:

```bash
cd scripts/demo/temporal
uv run python run_pretrain.py
```

By default this runs `run_finetuning(run_name="finetune", pretrain_run_name="pretrain")`
(pretraining is commented out, since the encoder already exists). The finetuned
checkpoint lands in `logs/shear_flow_ar/finetune/checkpoints/last.ckpt`.

To run a different pretrain source or run name, edit the call in `run_pretrain.py`,
or invoke the trainer directly:

```bash
python -m leads_foundry.train_network fit \
    --config scripts/demo/temporal/shear_flow_ar_finetune.yaml
```

### Conv-decoder + delta-prediction variant

`shear_flow_ar_finetune_convdelta.yaml` swaps the linear-unpatchify `VideoARHead`
for `VideoARConvHead`: stacked kernel==stride transposed convs (no uneven-overlap
checkerboard) plus a circular 3x3 mixing conv that couples neighboring patches,
predicting the next-frame *delta* — `pred = last_frame + delta_std * decoder(...)`
with `delta_std` = per-channel RMS(Δu) in normalized space, measured from the
train split. The mixing conv is zero-initialized so training starts from
persistence. Everything else (recipe, encoder, LoadBackbone) matches
`shear_flow_ar_finetune_cosine.yaml` for a clean A/B.

```bash
python -m leads_foundry.train_network fit \
    --config scripts/demo/temporal/shear_flow_ar_finetune_convdelta.yaml
```

## Phase 3 — Autoregressive rollout (inference)

`rollout.ipynb` loads the Phase 2 checkpoint and rolls the model out
autoregressively from a real initial condition taken from the **test** split.
It seeds the model with the first `context_len` ground-truth frames, then feeds
each single-frame prediction back in (sliding the context window) for an arbitrary
number of steps, and compares against the ground-truth continuation.

Open it with the project venv as the kernel
(`<path/to/venv>/bin/python`). Key knobs in the config cell:
`FINETUNE_RUN` (which Phase 2 run to load), `ROLLOUT_STEPS`, `TEST_TRAJ`, and
`START_T`. The notebook produces a per-step MAE-vs-horizon plot (errors compound
with rollout length) and a GT / prediction / error image grid per horizon.

## Smoke testing

Run a few steps on one GPU with tiny epochs to check shapes/wiring:

```bash
python -m leads_foundry.train_network fit \
    --config scripts/demo/temporal/videomae_pretrain.yaml \
    --trainer.max_steps 5 \
    --data.init_args.num_train_samples 8 \
    --data.init_args.num_val_samples 8 \
    --data.init_args.batch_size 1 \
    --data.init_args.num_workers 0
```

### Plotting smoke test (backbone-free)  — *TODO: promote to a CI test*

`smoke_plot.py` exercises the `VideoMAEVisualizationCallback` rendering path
*without* a trained model, backbone, or data. It builds a synthetic GT field with
sharp peaks, fabricates a "perfect" `norm_pix` prediction (= the per-patch-
normalized GT, i.e. exactly what an ideal head emits), and drives the callback's
`_reconstruct` / `_create_figure` directly.

```bash
cd scripts/demo/temporal && python smoke_plot.py   # writes smoke_plot.png
```

It doubles as a **correctness check** for the `norm_pix` inversion: with inversion
a perfect prediction reproduces the field at masked patches (`max|full-orig| ~
1e-7`); without it the same prediction is off by ~O(1), confirming that raw
`norm_pix` outputs are *not* in the GT's normalized space. **TODO (come back to
this):** move the two numerical asserts into `tests/` as a headless regression
guard on the token-order + inversion math, and drop the figure-saving.

## Components

| Piece | Location |
|-------|----------|
| DataModule (clip + AR) | `src/leads_foundry/datasets/shear_flow_data.py` |
| Per-channel normalizer | `leads_foundry.utils.normalizer.StaticFieldNormalizer` |
| Tube masking            | `leads_foundry.utils.mae.tube_masking` |
| Video backbone          | `leads_foundry.backbones.video_vit.VideoViTBackbone` |
| VideoMAE task/head      | `leads_foundry.tasks.video_mae` |
| AR task/head            | `leads_foundry.tasks.video_ar` |
| Pretrain + finetune driver | `scripts/demo/temporal/run_pretrain.py` |
| AR rollout notebook     | `scripts/demo/temporal/rollout.ipynb` |

## Notes / knobs

- **Memory**: the MAE decoder attends over all `N = 4096` tokens. Lower
  `batch_size`, `decoder_depth`, or `decoder_dim` if you hit OOM.
- **Multi-GPU**: uncomment `strategy: ddp_find_unused_parameters_true` and set
  `devices` to a list (e.g. `[0, 1]`).
- **AR context length**: keep `data.context_len` equal to the backbone `clip_len`
  so the pretrained `pos_embed` is reused without interpolation.
