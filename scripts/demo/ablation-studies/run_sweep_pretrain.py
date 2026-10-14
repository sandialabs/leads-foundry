# run_sweep.py
import subprocess
import yaml
import tempfile
from pathlib import Path


def run_basic_pretraining(
    shards, max_steps: int = 10, train_samples=None, mask_ratio=None
):
    # Load base config
    with open("steady_state.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = f"pretrain_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    if mask_ratio:
        run_name += f"_maskratio{mask_ratio}"

    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
        config["data"]["init_args"]["drop_last"] = (
            False  # We don't want to drop last...
        )
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name

    if mask_ratio:
        if mask_ratio > 1:
            mask_ratio /= 100
            print(f"Assuming mask ratio forgot to divide by 100: {mask_ratio}%.")
        assert mask_ratio < 1, "Mask ratio not less than 1."
        assert mask_ratio > 0, "Mask ratio cannot be negative."
        config["model"]["init_args"]["preprocess"]["init_args"]["mask_ratio"] = (
            mask_ratio
        )

        # If we're changing the mask ratio in the loop; it's for an ablation so no_discard
        config["model"]["init_args"]["preprocess"]["init_args"]["no_discard"] = True

    # Write temporary config
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        # Construct command
        cmd = [
            "uv",
            "run",
            "-m",
            "leads_foundry.train_network",
            "fit",
            "--config",
            temp_config,
            "--trainer.max_steps",
            f"{max_steps}",
        ]

        # Run training
        subprocess.run(
            cmd,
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
    train_samples=None,
    pretrained_train_samples=None,
):
    # Load base config
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if config_overrides:
        config_overrides(config)

    # Modify parameters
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
        config["data"]["init_args"]["drop_last"] = (
            False  # We don't want to drop last...
        )
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name

    # Point at the matching pretrain run's checkpoint
    pretrain_run_name = f"pretrain_{pretrained_shards}"
    if pretrained_train_samples:
        pretrain_run_name += f"_{pretrained_train_samples}"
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


def run_finetuning_nopretrain(
    shards,
    max_steps: int = 3,
    seed: int = 42,
    run_suffix: str = "",
    config_overrides=None,
    train_samples=None,
):
    # Load base config
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if config_overrides:
        config_overrides(config)

    # Modify parameters
    run_name = f"finetune_nopretrained_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    run_name += f"_seed{seed}{run_suffix}"

    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
        config["data"]["init_args"]["drop_last"] = (
            False  # We don't want to drop last...
        )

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
    shards,
    pretrained_shards: int,
    max_steps: int = 15000,
    seed: int = 42,
    train_samples=None,
    pretrained_train_samples=None,
    lr: float | None = None,
):
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    run_name = f"finetune_frozenbackbone_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    run_name += f"_pretrained_{pretrained_shards}"
    if pretrained_train_samples:
        run_name += f"_{pretrained_train_samples}"
    if lr is not None:
        run_name += f"_lr{lr:.0e}"
    run_name += f"_seed{seed}"

    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
        config["data"]["init_args"]["drop_last"] = False
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name

    pretrain_run_name = f"pretrain_{pretrained_shards}"
    if pretrained_train_samples:
        pretrain_run_name += f"_{pretrained_train_samples}"
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/{pretrain_run_name}/checkpoints/last.ckpt"
    )

    if lr is not None:
        config["optimizer"]["init_args"]["lr"] = lr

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
    # subprocess.run(["just", "cleanexperiment"])

    # for (shards, train_samples) in zip([1, 1, 1, 10, 100], [10, 100, None, None, None]):
    for shards, train_samples in zip([1000], [None]):
        print(f"\n{'=' * 50}")
        print(f"Pretraining with max_shards={shards} train_samples={train_samples}")
        print(f"{'=' * 50}\n")
        run_basic_pretraining(shards, max_steps=1_000_000, train_samples=train_samples)

    # lrs = [1e-5, 3e-5, 1e-4, 3e-4]
    # lrs = [1e-4, 3e-4, 1e-3]
    # wds = [0.0, 0.01, 0.1]

    # for lr, wd in itertools.product(lrs, wds):
    #     def overrides(config, lr=lr, wd=wd):
    #         config["optimizer"]["init_args"]["lr"] = lr
    #         config["optimizer"]["init_args"]["weight_decay"] = wd

    #     for (pretrained_shards, pretrained_train_samples) in zip([1000], [None]):
    #         for (shards, train_samples) in zip([1], [64]):
    #             print(f"\n{'=' * 50}\nFinetune {shards} samples={train_samples} pretrained={pretrained_shards} lr={lr} wd={wd}\n{'=' * 50}\n")
    #             run_finetuning(
    #                 shards,
    #                 pretrained_shards=pretrained_shards,
    #                 max_steps=2000,
    #                 seed=42,
    #                 train_samples=train_samples,
    #                 pretrained_train_samples=pretrained_train_samples,
    #                 run_suffix=f"_lr{lr:.0e}_wd{wd}",
    #                 config_overrides=overrides,
    #         )

    # for (pretrained_shards, pretrained_train_samples) in zip([1000], [None]):
    #     for (shards, train_samples) in zip([1], [64]):
    #         for seed in [42]:
    #             print(f"\n{'=' * 50}")
    #             print(f"Finetuning {shards} Samples={train_samples} with pretrained max_shards={pretrained_shards} train_samples={pretrained_train_samples}")
    #             print(f"{'=' * 50}\n")
    #             run_finetuning(
    #                 shards,
    #                 pretrained_shards=pretrained_shards,
    #                 max_steps=15000,
    #                 seed=seed,
    #                 train_samples=train_samples,
    #                 pretrained_train_samples=pretrained_train_samples,
    #             )

    # for (shards, train_samples) in zip([1, 1, 1, 10, 100], [10, 100, None, None, None]):
    #     for seed in [42]:
    #         print(f"\n{'=' * 50}")
    #         print(f"Finetuning with no pretraining max_shards={shards} train_samples={train_samples}")
    #         print(f"{'=' * 50}\n")
    #         run_finetuning_nopretrain(shards, max_steps=15000, seed=seed, train_samples=train_samples)

    # 1k and 100k data; looking at 9 different masks
    # for (shards, train_samples) in zip([1, 100], [None, None]):
    #     for mask_ratio in [20, 30, 40, 50, 60, 70, 80, 90]:
    #         print(f"\n{'=' * 50}")
    #         print(f"Pretraining on masking percentage {mask_ratio}% with max_shards={shards}")
    #         print(f"{'=' * 50}\n")
    #         run_basic_pretraining(shards, max_steps=100000, mask_ratio=mask_ratio)

    # for lr in [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]:
    #     for pretrained in [1000]:
    #         for (shards, train_samples) in zip([1], [64]):
    #             print(f"\n{'=' * 50}\nFrozen backbone: shards={shards} {train_samples} pretrained={pretrained} lr={lr}\n{'=' * 50}\n")
    #             run_finetuning_frozen_backbone(
    #                 shards,
    #                 pretrained_shards=pretrained,
    #                 max_steps=3000,
    #                 seed=42,
    #                 train_samples=train_samples,
    #                 lr=lr,
    #             )
