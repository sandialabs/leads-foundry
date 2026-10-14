"""Phase 2 (3D): finetune each pretrained backbone on the sincos f -> u task.

Four arms, run sequentially: one per phase-1 backbone plus a random-init control.
Everything else is held fixed, so the only difference between arms is which
pretraining distribution the encoder saw.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

BASE_CONFIG = "steady3d_finetune.yaml"
LOG_DIR = Path("logs/steady3d_finetune")

BACKBONES = {
    "sincos": "logs/steady3d/version_5/checkpoints/last.ckpt",
    "poly": "logs/steady3d_poly/version_5/checkpoints/last.ckpt",
    "mixed": "logs/steady3d_mixed/version_3/checkpoints/last.ckpt",
}
# Backbones above are now pretrained to 250k steps (extended from 150k -- see
# run_extend_pretrain_3d.py, TARGET_STEPS). Suffixed so this sweep doesn't
# overwrite the earlier 50k/150k-backbone finetune runs, kept for comparison.
# _low: low-data regime -- 1k train samples, IQRWithRolloff on the input with
# no output normalizer. The _revin runs (REVin in/out, mirroring the 2D setup)
# collapsed toward zero early in finetuning before recovering.
RUN_SUFFIX = "_250k_low"


def _loader_index(config) -> int:
    """Locate LoadBackbone by class_path rather than by position.

    The 2D drivers hardcode callbacks[2], which breaks silently whenever the
    callback list is reordered.
    """
    for i, cb in enumerate(config["trainer"]["callbacks"]):
        if cb["class_path"].rsplit(".", 1)[-1] == "LoadBackbone":
            return i
    raise RuntimeError(f"no LoadBackbone callback in {BASE_CONFIG}")


def run_finetune(pretrain, devices, max_steps: int = 25000, seed: int = 42):
    """pretrain: a key of BACKBONES, or None for the random-init control."""
    with open(BASE_CONFIG) as f:
        config = yaml.safe_load(f)

    run_name = (
        f"ft_sincos_from_{pretrain}{RUN_SUFFIX}"
        if pretrain
        else f"ft_sincos_scratch{RUN_SUFFIX}"
    )

    idx = _loader_index(config)
    if pretrain is None:
        config["trainer"]["callbacks"].pop(idx)
    else:
        ckpt = Path(BACKBONES[pretrain])
        if not ckpt.is_file():
            raise FileNotFoundError(f"{run_name}: missing pretrain checkpoint {ckpt}")
        config["trainer"]["callbacks"][idx]["init_args"]["path"] = str(ckpt)

    config["trainer"]["devices"] = list(devices)
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{run_name}.log"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    print(f"\n{'=' * 60}\n{run_name}  ->  {log_path}\n{'=' * 60}\n", flush=True)
    try:
        with open(log_path, "w") as log:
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
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    finally:
        Path(temp_config).unlink()


if __name__ == "__main__":
    devices = [0, 1]
    # for pretrain in ["mixed", None]:
    for pretrain in ["sincos", "poly"]:
        run_finetune(pretrain, devices=devices)
