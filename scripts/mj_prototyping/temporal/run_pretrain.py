# run_pretrain.py
#
# Minimal driver for VideoMAE pretraining + autoregressive (AR) finetuning on the
# shear_flow dataset.  Run from this directory (scripts/demo/temporal/) so logs
# land in ./logs and ./mlruns:
#
#     uv run python run_pretrain.py
#
# Phase 1 (pretrain) writes a VideoMAE encoder checkpoint to
#     logs/shear_flow/<pretrain_run_name>/checkpoints/last.ckpt
# Phase 2 (finetune) loads that encoder via the LoadBackbone callback and trains a
# VideoARHead for single-next-frame prediction, writing to
#     logs/shear_flow_ar/<finetune_run_name>/checkpoints/last.ckpt
#
# Profiling
# ---------
# Pass --profile to capture a PyTorch profiler trace for each phase:
#
#     uv run python run_pretrain.py --profile
#     uv run python run_pretrain.py --profile --profile-steps 100
#
# Chrome JSON traces land in ./logs/profiler/<run_name>/trace.pt.trace.json and
# can be opened in chrome://tracing or https://ui.perfetto.dev .
# Table summaries (sorted by cuda_time_total) are printed to stdout after each run.
#
import argparse
import subprocess
import tempfile
from pathlib import Path

import yaml


def _profiler_config(run_name: str) -> dict:
    return {
        "class_path": "lightning.pytorch.profilers.PyTorchProfiler",
        "init_args": {
            "dirpath": f"./logs/profiler/{run_name}",
            "filename": "trace",
            "export_to_chrome": True,
            "sort_by_key": "cuda_time_total",
            "row_limit": 30,
            "group_by_input_shapes": False,
            "record_module_names": True,
        },
    }


def run_pretraining(
    max_steps: int = 50000,
    run_name: str = "pretrain",
    profile: bool = False,
    profile_steps: int = 50,
    jitter: bool = False,
):
    with open("videomae_pretrain.yaml") as f:
        config = yaml.safe_load(f)

    config["model"]["init_args"]["preprocess"]["init_args"]["jitter"] = jitter
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name

    if profile:
        config["trainer"]["profiler"] = _profiler_config(run_name)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        subprocess.run(
            [
                "uv",
                "run",
                "-m",
                "leads_foundry.train_network",
                "fit",
                "--config",
                temp_config,
                "--trainer.max_steps",
                str(profile_steps if profile else max_steps),
            ],
            check=True,
        )
    finally:
        Path(temp_config).unlink()


def run_finetuning(
    max_steps: int = 20000,
    run_name: str = "finetune",
    pretrain_run_name: str = "pretrain",
    seed: int = 42,
    profile: bool = False,
    profile_steps: int = 50,
    jitter: bool = False,
):
    """AR finetuning: load the pretrained VideoMAE encoder, train a next-frame head.

    The pretrained encoder is read from the Phase 1 run (``pretrain_run_name``) via
    the ``LoadBackbone`` callback (callback index 1 in the finetune config).
    """
    with open("shear_flow_ar_finetune.yaml") as f:
        config = yaml.safe_load(f)

    config["model"]["init_args"]["jitter"] = jitter
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name

    config["trainer"]["callbacks"][1]["init_args"]["path"] = (
        f"logs/shear_flow/{pretrain_run_name}/checkpoints/last.ckpt"
    )

    if profile:
        config["trainer"]["profiler"] = _profiler_config(run_name)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        subprocess.run(
            [
                "uv",
                "run",
                "-m",
                "leads_foundry.train_network",
                "fit",
                "--config",
                temp_config,
                "--trainer.max_steps",
                str(profile_steps if profile else max_steps),
                "--seed_everything",
                str(seed),
            ],
            check=True,
        )
    finally:
        Path(temp_config).unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run VideoMAE pretrain + AR finetune")
    parser.add_argument(
        "--jitter",
        action="store_true",
        default=False,
        help="Enable patch jittering (Walrus arXiv 2511.15684). Runs are named *_jitter vs *_nojitter.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable PyTorch profiler (short run, traces saved to ./logs/profiler/)",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=50,
        metavar="N",
        help="Number of training steps when --profile is set (default: 50)",
    )
    args = parser.parse_args()

    suffix = "jitter" if args.jitter else "nojitter"
    pretrain_run = f"pretrain_{suffix}"
    finetune_run = f"finetune_{suffix}"

    print(f"\n{'=' * 50}")
    print(f"VideoMAE pretraining on shear_flow  [{suffix}]")
    print(f"{'=' * 50}\n")
    run_pretraining(
        max_steps=100_000,
        run_name=pretrain_run,
        profile=args.profile,
        profile_steps=args.profile_steps,
        jitter=args.jitter,
    )

    print(f"\n{'=' * 50}")
    print(f"Autoregressive finetuning on shear_flow  [{suffix}]")
    print(f"{'=' * 50}\n")
    run_finetuning(
        max_steps=100_000,
        run_name=finetune_run,
        pretrain_run_name=pretrain_run,
        profile=args.profile,
        profile_steps=args.profile_steps,
        jitter=args.jitter,
    )
