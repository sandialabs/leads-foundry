from lightning.pytorch.cli import LightningCLI
import torch
import matplotlib.pyplot as plt

import mlflow
# Enable system metrics logging

def plotPred(trainer, pl_module):
    """
    Create comparison plot of input, true solution, and prediction.

    Args:
        trainer: PyTorch Lightning trainer
        pl_module: Trained model module

    Returns:
        matplotlib Figure with three subplots
    """
    batch = next(iter(trainer.datamodule.train_dataloader()))
    batch = pl_module.transfer_batch_to_device(batch, pl_module.device, 0)

    inputs, outputs = batch
    inputs = inputs[0:1]
    outputs = outputs[0:1]

    # Generate predictions
    pl_module.eval()
    with torch.no_grad():
        preds_list = pl_module(inputs, preprocess_first=False)
        preds = preds_list[0]  # Extract first head output
    pl_module.train()

    # Create visualization
    fig, ax = plt.subplots(2, 2, figsize=(8, 6))

    im = ax[0,0].imshow(inputs[0,0].cpu())
    fig.colorbar(im, ax=ax[0,0])

    im = ax[0,1].imshow(inputs[0,1].cpu())
    fig.colorbar(im, ax=ax[0,1])

    im = ax[1,0].imshow(preds[1][0].cpu())
    fig.colorbar(im, ax=ax[1,0])

    im = ax[1,1].imshow(preds[0][0].cpu())
    fig.colorbar(im, ax=ax[1,1])

    fig.tight_layout()
    return fig

def cli_main():
    """Run Lightning CLI for training configuration."""
    _ = LightningCLI()


if __name__ == "__main__":
    cli_main()
