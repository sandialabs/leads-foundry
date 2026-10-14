# run_sweep.py
import subprocess
import yaml
import tempfile
from pathlib import Path


def run_basic_pretraining(shards, max_steps: int = 10):
    # Load base config
    with open("steady_state.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = f"pretrain_{shards}"
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name

    # Write temporary config
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        # Run training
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
                f"{max_steps}",
            ],
            check=True,
        )
    finally:
        # Cleanup
        Path(temp_config).unlink()


def run_finetuning(
    shards,
    pretrained_shards: int,
    max_steps: int = 3,
    seed: int = 42,
    run_suffix: str = "",
    config_overrides=None,
):
    # Load base config
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if config_overrides:
        config_overrides(config)

    # Modify parameters
    run_name = (
        f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}{run_suffix}"
    )
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/pretrain_{pretrained_shards}/checkpoints/last.ckpt"
    )

    # Write temporary config
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        # Run training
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
                f"{max_steps}",
                "--seed_everything",
                f"{seed}",
            ],
            check=True,
        )
    finally:
        # Cleanup
        Path(temp_config).unlink()


def run_finetuning_nopretrain(
    shards,
    max_steps: int = 3,
    seed: int = 42,
    run_suffix: str = "",
    config_overrides=None,
):
    # Load base config
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if config_overrides:
        config_overrides(config)

    # Modify parameters
    run_name = f"finetune_nopretrained_{shards}_seed{seed}{run_suffix}"
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name

    # Don't want to load
    config["trainer"]["callbacks"].pop(2)

    # Write temporary config
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        # Run training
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
                f"{max_steps}",
                "--seed_everything",
                f"{seed}",
            ],
            check=True,
        )
    finally:
        # Cleanup
        Path(temp_config).unlink()


def run_finetuning_frozen_backbone(
    shards, pretrained_shards: int, max_steps: int = 15000, seed: int = 42
):
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    run_name = (
        f"finetune_frozenbackbone_{shards}_pretrained_{pretrained_shards}_seed{seed}"
    )
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/pretrain_{pretrained_shards}/checkpoints/last.ckpt"
    )
    # Add freeze + sanity check callbacks
    config["trainer"]["callbacks"] += [
        {
            "class_path": "leads_foundry.callbacks.freeze_callbacks.FreezeBackbone",
            "init_args": {},
        },
        {
            "class_path": "leads_foundry.callbacks.freeze_callbacks.BackboneWeightSanityCheck",
            "init_args": {},
        },
    ]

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
                f"{max_steps}",
                "--seed_everything",
                f"{seed}",
            ],
            check=True,
        )
    finally:
        Path(temp_config).unlink()


if __name__ == "__main__":
    subprocess.run(["just", "cleanexperiment"])

    for shards in [1, 10, 100]:
        print(f"\n{'=' * 50}")
        print(f"Pretraining with max_shards={shards}")
        print(f"{'=' * 50}\n")
        run_basic_pretraining(shards, max_steps=100000)

    for pretrained in [1, 10, 100]:
        for shards in [1, 10, 100]:
            for seed in [42]:
                print(f"\n{'=' * 50}")
                print(f"Finetuning {shards} with pretrained max_shards={pretrained}")
                print(f"{'=' * 50}\n")
                run_finetuning(
                    shards,
                    pretrained_shards=pretrained,
                    max_steps=15000,
                    seed=seed,
                )

    for shards in [1, 10, 100]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(f"Finetuning with no pretraining max_shards={shards}")
            print(f"{'=' * 50}\n")
            run_finetuning_nopretrain(shards, max_steps=15000, seed=seed)

    for pretrained in [1, 10, 100]:
        for shards in [1, 10, 100]:
            for seed in [42]:
                print(f"\n{'=' * 50}")
                print(
                    f"Finetuning {shards} with pretrained max_shards={pretrained} but froze backbone"
                )
                print(f"{'=' * 50}\n")
                run_finetuning_frozen_backbone(
                    shards,
                    pretrained_shards=pretrained,
                    max_steps=15000,
                    seed=seed,
                )
