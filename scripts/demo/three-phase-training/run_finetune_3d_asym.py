"""Phase 2 (3D, asym families): finetune each asym-pretrained backbone on the
sincos f -> u task.

Same protocol as run_finetune_3d.py, but against the asymmetric-family
pretrains (200k steps, Aug 2026). The dataset families themselves changed for
these runs, so the scratch control must be re-run too -- the earlier _250k_low
scratch arm saw the old symmetric distribution and is not comparable.

Arms and GPUs are given on the command line so independent arms can run
concurrently on disjoint device pairs, e.g.:

    python run_finetune_3d_asym.py sincos poly --devices 0 1
    python run_finetune_3d_asym.py mixed scratch --devices 2 3
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

BASE_CONFIG = "steady3d_finetune.yaml"
LOG_DIR = Path("logs/steady3d_finetune")

BACKBONES = {
    "sincos": "logs/steady3d_asym/version_0/checkpoints/last.ckpt",
    "poly": "logs/steady3d_poly_asym/version_0/checkpoints/last.ckpt",
    "mixed": "logs/steady3d_mixed_asym/version_0/checkpoints/last.ckpt",
}
# _vlow: very low-data regime -- 512 train samples, IQRWithRolloff on the input with
# no output normalizer (see run_finetune_3d.py for the _revin history).
RUN_SUFFIX = "_asym_vlow"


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=[*BACKBONES, "scratch"])
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    for arm in args.arms:
        run_finetune(None if arm == "scratch" else arm, devices=args.devices)
