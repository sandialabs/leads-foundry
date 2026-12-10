from lightning.pytorch.cli import LightningCLI
import torch
import matplotlib.pyplot as plt
from leads_foundry import TaskHead, Tokenizer, Task, Output, Input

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
    fig, ax = plt.subplots(1, 5, figsize=(15, 3))

    im = ax[0].imshow(inputs[0,0].cpu())
    fig.colorbar(im, ax=ax[0])

    im = ax[1].imshow(outputs[0,0].cpu())
    fig.colorbar(im, ax=ax[1])

    im = ax[2].imshow(outputs[0,1].cpu())
    fig.colorbar(im, ax=ax[2])

    im = ax[3].imshow(preds[0,0].cpu())
    fig.colorbar(im, ax=ax[3])

    im = ax[4].imshow(preds[0,1].cpu())
    fig.colorbar(im, ax=ax[4])

    fig.tight_layout()
    return fig

import torch
import torch.nn as nn
from leads_foundry import TaskHead


class ConvBlock(nn.Module):
    """Two convolutions with BatchNorm and ReLU, with an optional residual connection."""

    def __init__(self, in_channels: int, out_channels: int, residual: bool = False):
        super().__init__()
        self.residual = residual and (in_channels == out_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        if self.residual:
            x = x + identity
        return self.relu(x)


class CNNSegmentationHead(TaskHead):
    """A classical CNN decoder head for dense prediction / segmentation.

    Progressively upsamples backbone features back to the input spatial resolution
    using transposed convolutions and ConvBlocks. For example, with upsample_factor=8
    and default settings, the decoder applies three 2x upsample stages:

        (B, 768, 16, 16) -> (B, 256, 32, 32) -> (B, 128, 64, 64)
                          -> (B, 64, 128, 128) -> (B, 1, 128, 128)
    """

    def __init__(
        self,
        num_features: int,
        num_output_classes: int = 1,
        upsample_factor: int = 8,
        decoder_channels: list[int] | None = None,
        residual: bool = True,
        dropout: float = 0.1,
        loss_type: str = "MSELoss",
    ):
        """
        Args:
            num_features: Number of channels from backbone output.
            num_output_classes: Number of output channels (1 for regression).
            upsample_factor: Total spatial upsampling factor (must be a power of 2).
            decoder_channels: Channel sizes for each decoder stage. Length must match
                the number of 2x upsample steps (log2(upsample_factor)). If None,
                defaults to halving channels at each stage.
            residual: Whether to use residual connections in ConvBlocks.
            dropout: Dropout probability between decoder stages.
            loss_type: "l1" for L1Loss, otherwise MSELoss.
        """
        super().__init__()

        assert (
            upsample_factor >= 1 and (upsample_factor & (upsample_factor - 1)) == 0
        ), f"upsample_factor must be a power of 2, got {upsample_factor}"

        num_upsample_steps = int(
            torch.tensor(upsample_factor, dtype=torch.float).log2().item()
        )

        if decoder_channels is None:
            # Default: halve channels at each stage, with a minimum of 64
            decoder_channels = []
            ch = num_features
            for _ in range(num_upsample_steps):
                ch = max(ch // 2, 64)
                decoder_channels.append(ch)

        assert len(decoder_channels) == num_upsample_steps, (
            f"decoder_channels length ({len(decoder_channels)}) must match "
            f"number of upsample steps ({num_upsample_steps})"
        )

        self.input_norm = nn.BatchNorm2d(num_features, affine=False)

        # Build decoder stages: each stage does 2x upsample + conv block
        stages = []
        in_ch = num_features
        for out_ch in decoder_channels:
            stages.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
                    nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
                    ConvBlock(out_ch, out_ch, residual=residual),
                )
            )
            in_ch = out_ch
        self.decoder = nn.ModuleList(stages)

        # Final 1x1 projection to output classes
        self.classifier = nn.Conv2d(
            decoder_channels[-1], num_output_classes, kernel_size=1
        )
        self.criterion = nn.L1Loss() if loss_type.lower() == "l1" else nn.MSELoss()

    def forward(self, feats: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            feats: Either (B, S, D) sequence tensor or (B, C, H, W) spatial tensor.
            kwargs: Should contain 'H' and 'W' if feats is a sequence.
        """
        #__import__('pdb').set_trace()
        if feats.ndim == 3:
            B, S, D = feats.shape
            H = 16 #kwargs.get("H")
            W = 16 #kwargs.get("W")
            assert H is not None and W is not None, (
                "H and W must be provided in kwargs when input is sequence format"
            )
            assert H * W == S, (
                f"Spatial dimensions H={H}, W={W} don't match sequence length S={S}"
            )
            feats = feats.permute(0, 2, 1).reshape(B, D, H, W)

        feats = self.input_norm(feats)

        for stage in self.decoder:
            feats = stage(feats)

        return self.classifier(feats)

    def loss(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.criterion(output, target)

from prodigyopt import Prodigy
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
        #import pdb
        #pdb.set_trace()
        #print(self.backbone._model.blocks[0].attn.qkv.lora.W_a.requires_grad)
        #self.log("W_a", self.backbone._model.blocks[0].attn.qkv.lora.W_a[0,0], prog_bar=True)
        #self.log("W_b", self.backbone._model.blocks[0].attn.qkv.lora.W_b[0,0], prog_bar=True)
        #self.log("W",self.backbone._model.blocks[0].attn.qkv.weight[0,0], prog_bar=True)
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
        #return torch.optim.AdamW(self.parameters(), lr=0.00001, weight_decay = 0.01)
        return Prodigy(self.parameters(), lr=.1, weight_decay=0.01, slice_p=1)

def cli_main():
    """Run Lightning CLI for training configuration."""
    _ = LightningCLI()


if __name__ == "__main__":
    cli_main()
