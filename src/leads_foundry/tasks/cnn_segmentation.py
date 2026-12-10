import torch
import torch.nn as nn
from leads_foundry import TaskHead, Normalizer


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
        normalizer: Normalizer | None = None,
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
        self.normalizer = normalizer

    def forward(self, feats: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            feats: Either (B, S, D) sequence tensor or (B, C, H, W) spatial tensor.
            kwargs: Should contain 'H' and 'W' if feats is a sequence.
        """
        if feats.ndim == 3:
            B, S, D = feats.shape
            H = kwargs.get("H")
            W = kwargs.get("W")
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

        out = self.classifier(feats)
        if self.normalizer is not None:
            out = self.normalizer.denormalize(out, kwargs)
        return out

    def loss(
        self, output: torch.Tensor, target: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        return self.criterion(output, target)
