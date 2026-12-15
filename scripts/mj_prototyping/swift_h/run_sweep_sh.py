# run_sweep.py
import subprocess
import yaml
import tempfile
from pathlib import Path


def run_basic_pretraining(samples, max_steps: int = 10, mask_ratio=None):
    # Load base config
    with open("sh_pretrain.yaml") as f:
        config = yaml.safe_load(f)

    # Modify parameters
    run_name = f"pretrain_{samples}"
    if mask_ratio:
        run_name += f"_maskratio{mask_ratio}"

    config["data"]["init_args"]["num_train_samples"] = samples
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


if __name__ == "__main__":
    # subprocess.run(["just", "cleanexperiment"])

    for train_samples in [1_000_000]:
        print(f"\n{'=' * 50}")
        print(f"Pretraining with num_samples={train_samples}")
        print(f"{'=' * 50}\n")
        run_basic_pretraining(train_samples, max_steps=1_000_000)
