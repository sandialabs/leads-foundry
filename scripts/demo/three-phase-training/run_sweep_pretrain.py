# run_sweep.py
import subprocess
import yaml
import tempfile
from datetime import datetime
from pathlib import Path


def run_basic_pretraining(shards, max_steps: int = 10):
    # Load base config
    with open("allen_cahn.yaml") as f:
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


def run_finetuning(shards, pretrained_shards: int, max_steps: int = 3, seed: int = 42):
    # Load base config
    with open("allen_cahn_finetune.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}"
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/allen_cahn/pretrain_{pretrained_shards}/checkpoints/last.ckpt"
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


def run_finetuning_physics(
    shards, pretrained_shards: int, max_steps: int = 3, seed: int = 42
):
    # print('This should be used **after** finetuning on available data')

    # Load base config
    with open("allen_cahn_physics.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}"
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = "ft_physics"
    config["trainer"]["logger"][1]["init_args"]["run_name"] = "ft_physics"
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/allen_cahn/{run_name}/checkpoints/last.ckpt"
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


def run_finetuning_nopretrain(shards, max_steps: int = 3, seed: int = 42):
    # Load base config
    with open("allen_cahn_finetune.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = f"finetune_nopretrained_{shards}_seed{seed}"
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


def run_finetuning_physics_nofinetune(
    shards, pretrained_shards: int, max_steps: int = 3, seed: int = 42
):
    """Phase 3 physics starting from pretrained backbone only (skips phase 2 data finetune)."""
    with open("allen_cahn_physics.yaml") as f:
        config = yaml.safe_load(f)

    run_name = (
        f"ft_physics_nofinetune_{shards}_pretrained_{pretrained_shards}_seed{seed}"
    )
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    # Load only the backbone (not the full model) from the pretrain checkpoint
    config["trainer"]["callbacks"][2] = {
        "class_path": "leads_foundry.callbacks.LoadBackbone",
        "init_args": {
            "reset_global_step": True,
            "path": f"logs/allen_cahn/pretrain_{pretrained_shards}/checkpoints/last.ckpt",
        },
    }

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


def run_finetuning_physics_nopretrain(shards, max_steps: int = 3, seed: int = 42):
    """Phase 3 physics starting from random init (no pretrain, no data finetune)."""
    with open("allen_cahn_physics.yaml") as f:
        config = yaml.safe_load(f)

    run_name = f"ft_physics_nopretrain_{shards}_seed{seed}"
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    # Don't load any weights
    config["trainer"]["callbacks"].pop(2)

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


def run_finetuning_frozen_backbone(
    shards, pretrained_shards: int, max_steps: int = 15000, seed: int = 42
):
    with open("allen_cahn_finetune.yaml") as f:
        config = yaml.safe_load(f)

    run_name = (
        f"finetune_frozenbackbone_{shards}_pretrained_{pretrained_shards}_seed{seed}"
    )
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/allen_cahn/pretrain_{pretrained_shards}/checkpoints/last.ckpt"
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


def run_finetuning_transition(
    shards,
    pretrained_shards: int,
    max_steps: int = 25000,
    seed: int = 42,
    anneal_steps: int = 20000,
    start_step: int = 1000,
):
    """Phase 3: loads phase-2 finetuned weights and anneals physics_weight 0 -> 1."""
    with open("allen_cahn_transition.yaml") as f:
        config = yaml.safe_load(f)

    run_name = f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    transition_name = f"ft_transition_{timestamp}"
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = transition_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = transition_name
    # Load from phase-2 data-finetuned checkpoint
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/allen_cahn/{run_name}/checkpoints/last.ckpt"
    )
    # Override annealer params
    config["trainer"]["callbacks"][4]["init_args"]["anneal_steps"] = anneal_steps
    config["trainer"]["callbacks"][4]["init_args"]["start_step"] = start_step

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
    # subprocess.run(["just", "cleanexperiment"])

    # for shards in [10]:
    #    print(f"\n{'=' * 50}")
    #    print(f"Pretraining with max_shards={shards}")
    #    print(f"{'=' * 50}\n")
    #    run_basic_pretraining(shards, max_steps=100000)

    # for pretrained in [10]:
    #    for shards in [10]:
    #        for seed in [42]:
    #            print(f"\n{'=' * 50}")
    #            print(f"Finetuning {shards} with pretrained max_shards={pretrained}")
    #            print(f"{'=' * 50}\n")
    #            run_finetuning(
    #                shards, pretrained_shards=pretrained, max_steps=25000, seed=seed
    #            )

    for pretrained in [10]:
        for shards in [10]:
            for seed in [42]:
                print(f"\n{'=' * 50}")
                print(f"Finetuning {shards} with pretrained max_shards={pretrained}")
                print(f"{'=' * 50}\n")
                run_finetuning_physics(
                    shards, pretrained_shards=pretrained, max_steps=25000, seed=seed
                )

    # for pretrained in [10]:
    #     for shards in [10]:
    #         for seed in [42]:
    #             print(f"\n{'=' * 50}")
    #             print(f"Transition finetuning {shards} with pretrained max_shards={pretrained}")
    #             print(f"{'=' * 50}\n")
    #             run_finetuning_transition(
    #                 shards, pretrained_shards=pretrained, max_steps=25000, seed=seed
    #             )

    for shards in [10]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(
                f"Finetuning with physics but no **finetuning** with sin-cos max_shards={shards}"
            )
            print(f"{'=' * 50}\n")
            run_finetuning_physics_nofinetune(
                shards, pretrained_shards=10, max_steps=25000, seed=seed
            )

    for shards in [10]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(
                f"Finetuning with physics but no **finetuning** or pretraining! max_shards={shards}"
            )
            print(f"{'=' * 50}\n")
            run_finetuning_physics_nopretrain(shards, max_steps=25000, seed=seed)

    # for pretrained in [1, 10, 100]:
    #     for shards in [1, 10, 100]:
    #         for seed in [42]:
    #             print(f"\n{'=' * 50}")
    #             print(
    #                 f"Finetuning {shards} with pretrained max_shards={pretrained} but froze backbone"
    #             )
    #             print(f"{'=' * 50}\n")
    #             run_finetuning_frozen_backbone(
    #                 shards, pretrained_shards=pretrained, max_steps=15000, seed=seed
    #             )
