import torch
from torch import nn

import matplotlib
import matplotlib.pyplot as plt
from lightning.pytorch.cli import LightningCLI
from torchvision.ops import MLP

from leads_foundry import TaskHead, Tokenizer, Task, Output, Input

matplotlib.use("agg")


# ============================================================================
# Tokenizers
# ============================================================================


class MLPTokenizer(Tokenizer):
    """Simple MLP-based tokenizer for converting raw inputs to backbone format."""

    def __init__(self, dimi: int, layers: list[int]):
        super().__init__()
        self.mlp = MLP(dimi, layers, activation_layer=nn.ELU)

    def forward(self, x: Input, **kwargs) -> Output:
        """Apply MLP transformation and pass through kwargs."""
        return self.mlp(x), kwargs


class MLPTokenizerSPNN(Tokenizer):
    """
    Spatiotemporal tokenizer for SPNN data.
    Concatenates spatial coordinates (p, x), time (t), and field values (u).
    """

    def __init__(self, dimi: int, layers: list[int]):
        super().__init__()
        self.mlp = MLP(dimi, layers, activation_layer=nn.ELU)

    def forward(self, inputs: Input, **kwargs) -> Output:
        """
        Args:
            inputs: Tuple of (p, x, t, u) where:
                p: spatial coordinates
                x: additional spatial features
                t: time steps
                u: field values
        """
        p, x, t, u = inputs

        # Concatenate features for each time step
        m = [
            torch.concat((p, x, u, ti[:, None]), dim=1) for ti in torch.unbind(t, dim=1)
        ]
        m = torch.stack(m, dim=1)

        return self.mlp(m), kwargs


# ============================================================================
# Task Heads
# ============================================================================


class MLPTaskHead(TaskHead):
    """Simple MLP head for regression tasks."""

    def __init__(self, dimi: int, layers: list[int]):
        super().__init__()
        self.mlp = MLP(dimi, layers, activation_layer=nn.ELU)

    def forward(self, v: Input, **kwargs) -> torch.Tensor:
        """Project backbone features to output space."""
        return self.mlp(v)


# ============================================================================
# Tasks
# ============================================================================


class MSETask(Task):
    """Supervised regression task with MSE loss."""

    def __init__(self, backbone, taskhead, tokenizer=None, preprocess=None, **kwargs):
        super().__init__(
            backbone=backbone,
            taskhead=taskhead,
            tokenizer=tokenizer,
            preprocess=preprocess,
            **kwargs,
        )
        # Ignore module attributes - already saved by PyTorch
        self.save_hyperparameters(
            ignore=["backbone", "taskhead", "tokenizer", "preprocess"]
        )

    def training_step(self, batch, batch_idx):
        """Training step with MSE loss."""
        inputs, target = batch

        # Pipeline: inputs → tokenizer → backbone → taskhead
        outputs = self.forward(inputs, preprocess_first=False)
        output = outputs[0]  # Single head output

        loss = nn.functional.mse_loss(output, target)
        self.log("loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step with MSE loss and RRSE metric."""
        inputs, target = batch

        outputs = self.forward(inputs, preprocess_first=False)
        output = outputs[0]

        # Compute MSE loss
        loss = nn.functional.mse_loss(output, target)
        self.log("val_loss", loss, prog_bar=True)

        # Compute relative root square error
        rrse = torch.sqrt(loss / (target**2).mean())
        self.log("rrse", rrse, prog_bar=True)

        return loss

    def configure_optimizers(self):
        """Configure Adam optimizer with default learning rate."""
        return torch.optim.Adam(self.parameters(), lr=1e-3)


# ============================================================================
# Visualization
# ============================================================================


def plotPred(trainer, pl_module):
    """
    Create comparison plot of input, true solution, and prediction.

    Args:
        trainer: PyTorch Lightning trainer
        pl_module: Trained model module

    Returns:
        matplotlib Figure with three subplots
    """
    tri = trainer.datamodule.data.tri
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

    # Create visualization
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))

    # Plot input (RHS)
    im = ax[0].tripcolor(tri, inputs[0].cpu(), shading="gouraud")
    fig.colorbar(im, ax=ax[0])
    ax[0].set_title("RHS")

    # Plot ground truth
    im = ax[1].tripcolor(tri, outputs[0].cpu(), shading="gouraud")
    fig.colorbar(im, ax=ax[1])
    ax[1].set_title("True Solution")

    # Plot prediction
    im = ax[2].tripcolor(tri, preds[0].detach().cpu(), shading="gouraud")
    fig.colorbar(im, ax=ax[2])
    ax[2].set_title("Prediction")

    fig.tight_layout()
    return fig


# ============================================================================
# CLI Entry Point
# ============================================================================

        
def cli_main():
    """Run Lightning CLI for training configuration."""
    _ = LightningCLI()


if __name__ == "__main__":
    cli_main()
