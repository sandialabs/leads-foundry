import warnings
import torch
from lightning.pytorch.cli import LightningCLI

warnings.filterwarnings(
    "ignore", message="Please use the new API settings to control TF32 behavior.*"
)
torch.set_float32_matmul_precision("medium")


def cli_main():
    _ = LightningCLI(run=True, save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    cli_main()
