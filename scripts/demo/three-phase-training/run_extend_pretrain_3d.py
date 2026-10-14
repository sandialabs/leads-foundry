"""Resume-and-extend phase 1 (3D): continue each of the three MAE backbones
past their original 50k-step pretrain, none of which had converged (val_loss
was still falling at step 50000 for all three).

Resumes via --ckpt_path from each backbone's last.ckpt (restores optimizer
state + global_step) and raises --trainer.max_steps to TARGET_STEPS. Same
config files as the original pretrains (steady3d_pretrain{,_poly,_mixed}.yaml)
-- only the two CLI overrides differ. Runs all three concurrently since they
sit on disjoint GPU pairs and the node currently has no other jobs on it.

Each run gets a fresh CSVLogger version / MLFlow run rather than continuing
the old one in place (Lightning's CSVLogger doesn't cleanly append across
process restarts) -- when plotting, concatenate the pre- and post-extension
metrics.csv files on `step`.

Passing --ckpt_path makes LightningCLI._parse_ckpt_path re-parse the
checkpoint's saved `hyper_parameters` as if it were the --model config (so a
bare `fit --ckpt_path X` with no --config can still reconstruct the model).
Task.save_hyperparameters() here saves the raw constructor kwargs -- including
already-instantiated nn.Module args -- which round-trip through jsonargparse
as `_class_path`-keyed dicts that the re-parse step chokes on, since we're
already supplying a full --config and don't need the checkpoint to supply one.
So each resume ckpt is a copy with `hyper_parameters` stripped; only that
metadata dict is dropped, not the weights/optimizer state that fit() actually
restores.
"""

import subprocess
import sys
from pathlib import Path

import torch

TARGET_STEPS = 250000
LOG_DIR = Path("logs/extend_pretrain_3d")

RUNS = {
    "sincos": {
        "config": "steady3d_pretrain.yaml",
        "ckpt": "logs/steady3d/version_4/checkpoints/last.ckpt",
    },
    "poly": {
        "config": "steady3d_pretrain_poly.yaml",
        "ckpt": "logs/steady3d_poly/version_4/checkpoints/last.ckpt",
    },
    "mixed": {
        "config": "steady3d_pretrain_mixed.yaml",
        "ckpt": "logs/steady3d_mixed/version_2/checkpoints/last.ckpt",
    },
}


def prepare_resume_ckpt(name: str, ckpt: Path) -> Path:
    """Copy `ckpt` with its `hyper_parameters` entry stripped; see module docstring."""
    # Key the cached copy on the source's global_step so re-running with a newer
    # source checkpoint doesn't silently reuse a stale copy from a prior extension.
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    resume_ckpt = LOG_DIR / f"{name}_resume_step{checkpoint['global_step']}.ckpt"
    if resume_ckpt.is_file():
        return resume_ckpt
    checkpoint.pop("hyper_parameters", None)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, resume_ckpt)
    return resume_ckpt


def launch(name, config, ckpt, seed: int = 42):
    ckpt = Path(ckpt)
    if not ckpt.is_file():
        raise FileNotFoundError(f"{name}: missing checkpoint {ckpt}")
    ckpt = prepare_resume_ckpt(name, ckpt)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}_extend.log"
    log_file = open(log_path, "w")

    print(f"{name}: resuming {ckpt} -> {TARGET_STEPS} steps, log -> {log_path}")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "leads_foundry.train_network",
            "fit",
            "--config",
            config,
            "--trainer.max_steps",
            f"{TARGET_STEPS}",
            "--ckpt_path",
            str(ckpt),
            "--seed_everything",
            f"{seed}",
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    return name, proc, log_file


if __name__ == "__main__":
    procs = [launch(name, r["config"], r["ckpt"]) for name, r in RUNS.items()]

    failed = []
    for name, proc, log_file in procs:
        ret = proc.wait()
        log_file.close()
        status = "ok" if ret == 0 else f"FAILED (exit {ret})"
        print(f"{name}: {status}")
        if ret != 0:
            failed.append(name)

    if failed:
        raise SystemExit(f"extension failed for: {', '.join(failed)}")
