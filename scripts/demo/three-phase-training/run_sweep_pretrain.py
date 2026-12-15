# run_sweep.py
import subprocess
import yaml
import tempfile
from datetime import datetime
from pathlib import Path


RUN_SUFFIX = "_cnn_decoder"


def run_basic_pretraining(
    shards,
    max_steps: int = 10,
    train_samples=None,
    mask_ratio=None,
    device=None,
    run_suffix: str = RUN_SUFFIX,
):
    # Load base config
    with open("allen_cahn.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters. Mirrors ablation-studies/run_sweep_pretrain_parallel.py.
    run_name = f"pretrain_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    if mask_ratio:
        run_name += f"_maskratio{mask_ratio}"
    run_name += run_suffix

    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    if device is not None:
        config["trainer"]["devices"] = [device]
        config["trainer"]["strategy"] = "auto"

    if mask_ratio:
        if mask_ratio > 1:
            mask_ratio /= 100
            print(f"Assuming mask ratio forgot to divide by 100: {mask_ratio}%.")
        assert mask_ratio < 1, "Mask ratio not less than 1."
        assert mask_ratio > 0, "Mask ratio cannot be negative."
        config["model"]["init_args"]["preprocess"]["init_args"]["mask_ratio"] = (
            mask_ratio
        )
        # If we're changing the mask ratio in the loop, keep all masked patches
        # so the ablation changes only the mask ratio.
        config["model"]["init_args"]["preprocess"]["init_args"]["no_discard"] = True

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
    run_suffix: str = RUN_SUFFIX,
    config_overrides=None,
    train_samples=None,
    pretrained_train_samples=None,
    device=None,
):
    # Load base config
    with open("allen_cahn_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if config_overrides:
        config_overrides(config)

    # Modify parameters. Mirrors ablation-studies/run_sweep_pretrain_parallel.py.
    run_name = f"finetune_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    run_name += f"_pretrained_{pretrained_shards}"
    if pretrained_train_samples:
        run_name += f"_{pretrained_train_samples}"
    run_name += f"_seed{seed}{run_suffix}"

    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    if device is not None:
        config["trainer"]["devices"] = [device]
        config["trainer"]["strategy"] = "auto"

    pretrain_run_name = f"pretrain_{pretrained_shards}"
    if pretrained_train_samples:
        pretrain_run_name += f"_{pretrained_train_samples}"
    pretrain_run_name += run_suffix
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/{pretrain_run_name}/checkpoints/last.ckpt"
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
    shards,
    pretrained_shards: int,
    max_steps: int = 3,
    seed: int = 42,
    run_suffix: str = RUN_SUFFIX,
    device=None,
):
    # print('This should be used **after** finetuning on available data')

    # Load base config
    with open("allen_cahn_physics.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = (
        f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}{run_suffix}"
    )
    physics_run_name = f"ft_physics{run_suffix}"
    config["data"]["init_args"]["max_shards"] = shards
    if device is not None:
        config["trainer"]["devices"] = [device]
        config["trainer"]["strategy"] = "auto"
    config["trainer"]["logger"][0]["init_args"]["version"] = physics_run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = physics_run_name
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/{run_name}/checkpoints/last.ckpt"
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
    run_suffix: str = RUN_SUFFIX,
    config_overrides=None,
    train_samples=None,
    device=None,
):
    # Load base config
    with open("allen_cahn_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if config_overrides:
        config_overrides(config)

    # Modify parameters. Mirrors ablation-studies/run_sweep_pretrain_parallel.py.
    run_name = f"finetune_nopretrained_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    run_name += f"_seed{seed}{run_suffix}"

    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    if device is not None:
        config["trainer"]["devices"] = [device]
        config["trainer"]["strategy"] = "auto"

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
    shards,
    pretrained_shards: int,
    max_steps: int = 3,
    seed: int = 42,
    run_suffix: str = RUN_SUFFIX,
    device=None,
):
    """Phase 3 physics starting from pretrained backbone only (skips phase 2 data finetune)."""
    with open("allen_cahn_physics.yaml") as f:
        config = yaml.safe_load(f)

    run_name = f"ft_physics_nofinetune_{shards}_pretrained_{pretrained_shards}_seed{seed}{run_suffix}"
    config["data"]["init_args"]["max_shards"] = shards
    if device is not None:
        config["trainer"]["devices"] = [device]
        config["trainer"]["strategy"] = "auto"
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    # Load only the backbone (not the full model) from the pretrain checkpoint
    config["trainer"]["callbacks"][2] = {
        "class_path": "leads_foundry.callbacks.LoadBackbone",
        "init_args": {
            "reset_global_step": True,
            "path": f"logs/steady_state/pretrain_{pretrained_shards}{run_suffix}/checkpoints/last.ckpt",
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


def run_finetuning_physics_nopretrain(
    shards,
    max_steps: int = 3,
    seed: int = 42,
    run_suffix: str = RUN_SUFFIX,
    device=None,
):
    """Phase 3 physics starting from random init (no pretrain, no data finetune)."""
    with open("allen_cahn_physics.yaml") as f:
        config = yaml.safe_load(f)

    run_name = f"ft_physics_nopretrain_{shards}_seed{seed}{run_suffix}"
    config["data"]["init_args"]["max_shards"] = shards
    if device is not None:
        config["trainer"]["devices"] = [device]
        config["trainer"]["strategy"] = "auto"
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
    shards,
    pretrained_shards: int,
    max_steps: int = 15000,
    seed: int = 42,
    run_suffix: str = RUN_SUFFIX,
    device=None,
):
    with open("allen_cahn_finetune.yaml") as f:
        config = yaml.safe_load(f)

    run_name = f"finetune_frozenbackbone_{shards}_pretrained_{pretrained_shards}_seed{seed}{run_suffix}"
    config["data"]["init_args"]["max_shards"] = shards
    if device is not None:
        config["trainer"]["devices"] = [device]
        config["trainer"]["strategy"] = "auto"
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/pretrain_{pretrained_shards}{run_suffix}/checkpoints/last.ckpt"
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
    run_suffix: str = RUN_SUFFIX,
    device=None,
):
    """Phase 3: loads phase-2 finetuned weights and anneals physics_weight 0 -> 1."""
    with open("allen_cahn_transition.yaml") as f:
        config = yaml.safe_load(f)

    run_name = (
        f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}{run_suffix}"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    transition_name = f"ft_transition{run_suffix}_{timestamp}"
    config["data"]["init_args"]["max_shards"] = shards
    if device is not None:
        config["trainer"]["devices"] = [device]
        config["trainer"]["strategy"] = "auto"
    config["trainer"]["logger"][0]["init_args"]["version"] = transition_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = transition_name
    # Load from phase-2 data-finetuned checkpoint
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/{run_name}/checkpoints/last.ckpt"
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

    # Set this to the single GPU you want all runs in this script to use today.
    # The helper functions set trainer.devices=[GPU] and trainer.strategy="auto".
    GPU = 6

    for shards in [10]:
        print(f"\n{'=' * 50}")
        print(f"Pretraining with max_shards={shards}")
        print(f"{'=' * 50}\n")
        run_basic_pretraining(shards, max_steps=1000000, device=GPU)

    for pretrained in [10]:
        for shards in [10]:
            for seed in [42]:
                print(f"\n{'=' * 50}")
                print(f"Finetuning {shards} with pretrained max_shards={pretrained}")
                print(f"{'=' * 50}\n")
                run_finetuning(
                    shards,
                    pretrained_shards=pretrained,
                    max_steps=50000,
                    seed=seed,
                    device=GPU,
                )

    for pretrained in [10]:
        for shards in [10]:
            for seed in [42]:
                print(f"\n{'=' * 50}")
                print(f"Finetuning {shards} with pretrained max_shards={pretrained}")
                print(f"{'=' * 50}\n")
                run_finetuning_physics(
                    shards,
                    pretrained_shards=pretrained,
                    max_steps=25000,
                    seed=seed,
                    device=GPU,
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
                shards,
                pretrained_shards=10,
                max_steps=25000,
                seed=seed,
                device=GPU,
            )

    for shards in [10]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(
                f"Finetuning with physics but no **finetuning** or pretraining! max_shards={shards}"
            )
            print(f"{'=' * 50}\n")
            run_finetuning_physics_nopretrain(
                shards, max_steps=25000, seed=seed, device=GPU
            )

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
