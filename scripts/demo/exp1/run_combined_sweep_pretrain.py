# run_sweep.py
import subprocess
import yaml
import tempfile
from pathlib import Path


def run_basic_pretraining(max_steps: int = 10):
    # Load base config
    with open("combined_pretraining.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = "pretrain_combined"
    config["trainer"]["devices"] = [4]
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


def run_finetuning(shards, max_steps: int = 3, seed: int = 42):
    # Load base config
    with open("allen_cahn_finetune.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = f"finetune_{shards}_seed{seed}"
    config["trainer"]["devices"] = [4]
    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["name"] = "combined_pretrain"
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["experiment_name"] = "combined_pretrain"
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        "logs/combined_pretrain/pretrain_combined/checkpoints/last.ckpt"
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


if __name__ == "__main__":
    # subprocess.run(["just", "cleanexperiment"])

    # print(f"\n{'='*50}")
    # print(f"Pretraining with both data")
    # print(f"{'='*50}\n")
    # run_basic_pretraining(max_steps=200000)

    for shards in [1, 10, 100]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(f"Finetuning {shards} with pretrained combined")
            print(f"{'=' * 50}\n")
            run_finetuning(shards, max_steps=15000, seed=seed)

