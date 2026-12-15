# run_dualnorm.py
#
# Phase-3 runs with the dual-norm residual head ("Head A"): the physics loss is
# ||-lap u + u^3 - f||^2 in the discrete H^{-s} norm (see DualNormAllenCahnHead)
# instead of the Deep Ritz energy. Mirrors run_sweep_pretrain.py so the arms are
# directly comparable to the existing ft_physics* energy runs:
#
#   ft_dualnorm                      <- phase-2 checkpoint (full three-phase)
#   ft_dualnorm_nofinetune_...       <- phase-1 backbone only (skip phase 2)
#   ft_dualnorm_nopretrain_...       <- random init (physics-only baseline)
#
# Uses sys.executable so it runs under whatever python launches this script
# (i.e. the leads venv).
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

BASE_CONFIG = "allen_cahn_dualnorm.yaml"
RUN_SUFFIX = "_cnn_decoder"


def _launch(config, max_steps: int, seed: int):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "leads_foundry.train_network",
                "fit",
                "--config",
                temp_config,
                "--trainer.max_steps",
                f"{max_steps}",
                "--seed_everything",
                f"{seed}",
            ],
            check=True,
        )
    finally:
        Path(temp_config).unlink()


def _base_config(shards, run_name: str, dual_s: float):
    with open(BASE_CONFIG) as f:
        config = yaml.safe_load(f)

    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["model"]["init_args"]["taskhead"]["init_args"]["dual_s"] = dual_s
    return config


def run_dualnorm_physics(
    shards,
    pretrained_shards: int,
    max_steps: int = 25000,
    seed: int = 42,
    dual_s: float = 1.0,
):
    """Full three-phase: load the phase-2 data-finetuned checkpoint."""
    run_name = (
        f"ft_dualnorm{RUN_SUFFIX}"
        if dual_s == 1.0
        else f"ft_dualnorm_s{dual_s}{RUN_SUFFIX}"
    )
    config = _base_config(shards, run_name, dual_s)
    phase2 = f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}{RUN_SUFFIX}"
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/{phase2}/checkpoints/last.ckpt"
    )
    _launch(config, max_steps, seed)


def run_residual_strongform(
    shards, pretrained_shards: int, max_steps: int = 25000, seed: int = 42
):
    """Phase 3 with the plain strong-form (FD2) residual, as a controlled baseline.

    Implemented as dual_s=0: the weight (lam+1)^0 == 1, and by Parseval the
    spectral loss then equals area * MSE(-lap_h u + u^3 - f) exactly (verified to
    float32 roundoff). So the ONLY difference vs ft_dualnorm is the norm exponent.
    """
    run_name = f"ft_residual{RUN_SUFFIX}"
    config = _base_config(shards, run_name, dual_s=0.0)
    phase2 = f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}{RUN_SUFFIX}"
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/{phase2}/checkpoints/last.ckpt"
    )
    _launch(config, max_steps, seed)


def run_dualnorm_nofinetune(
    shards,
    pretrained_shards: int,
    max_steps: int = 25000,
    seed: int = 42,
    dual_s: float = 1.0,
):
    """Phase 3 from the pretrained backbone only (skips phase 2 data finetune)."""
    run_name = f"ft_dualnorm_nofinetune_{shards}_pretrained_{pretrained_shards}_seed{seed}{RUN_SUFFIX}"
    config = _base_config(shards, run_name, dual_s)
    # Load only the backbone (not the full model) from the pretrain checkpoint
    config["trainer"]["callbacks"][2] = {
        "class_path": "leads_foundry.callbacks.LoadBackbone",
        "init_args": {
            "reset_global_step": True,
            "path": f"logs/steady_state/pretrain_{pretrained_shards}{RUN_SUFFIX}/checkpoints/last.ckpt",
        },
    }
    _launch(config, max_steps, seed)


def run_dualnorm_nopretrain(
    shards, max_steps: int = 25000, seed: int = 42, dual_s: float = 1.0
):
    """Phase 3 from random init (no pretrain, no data finetune)."""
    run_name = f"ft_dualnorm_nopretrain_{shards}_seed{seed}{RUN_SUFFIX}"
    config = _base_config(shards, run_name, dual_s)
    # Don't load any weights
    config["trainer"]["callbacks"].pop(2)
    _launch(config, max_steps, seed)


def run_residual_strongform_nopretrain(shards, max_steps: int = 25000, seed: int = 42):
    """Strong-form (FD2) residual from random init: no pretrain, no finetune, dual_s=0.

    Companion to run_residual_strongform (strong-form from the phase-2 checkpoint):
    isolates whether the collapse is caused by the strong-form loss itself rather
    than the warm start. Same dual_s=0 => area * MSE(-lap_h u + u^3 - f) by Parseval.
    """
    run_name = f"ft_residual_nopretrain_{shards}_seed{seed}{RUN_SUFFIX}"
    config = _base_config(shards, run_name, dual_s=0.0)
    # Don't load any weights (random init)
    config["trainer"]["callbacks"].pop(2)
    # Single GPU (7): drop DDP so no find_unused_parameters overhead.
    config["trainer"]["devices"] = [7]
    config["trainer"]["strategy"] = "auto"
    _launch(config, max_steps, seed)


if __name__ == "__main__":
    # Primary arm: warm start from the existing phase-2 checkpoint
    # (logs/steady_state/finetune_10_pretrained_10_seed42_cnn_decoder). Phases 1-2 are NOT rerun.
    for shards in [10]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(f"Dual-norm phase 3 from phase-2 checkpoint, max_shards={shards}")
            print(f"{'=' * 50}\n")
            run_dualnorm_physics(
                shards, pretrained_shards=10, max_steps=25000, seed=seed
            )

    # Ablation arms — uncomment to run (compare against ft_physics_nofinetune_* /
    # ft_physics_nopretrain_* from the energy head):

    # for shards in [10]:
    #     for seed in [42]:
    #         run_dualnorm_nofinetune(
    #             shards, pretrained_shards=10, max_steps=25000, seed=seed
    #         )

    # for shards in [10]:
    #     for seed in [42]:
    #         run_dualnorm_nopretrain(shards, max_steps=25000, seed=seed)

    # s=2 variant (flat jitter response):
    # run_dualnorm_physics(10, pretrained_shards=10, max_steps=25000, seed=42, dual_s=2.0)

    # Strong-form (FD2) residual baseline — identical head, s=0. Expect the
    # documented failure mode (huge initial loss, zero-plateau); run it to
    # quantify the "why an energy / why a dual norm" claim for the paper:
    # run_residual_strongform(10, pretrained_shards=10, max_steps=25000, seed=42)
