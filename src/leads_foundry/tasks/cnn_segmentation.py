import math
import torch
import torch.nn as nn
from leads_foundry import TaskHead, Normalizer


# CHANGED: helper for norm construction.
def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(channels, max_groups), channels)


class ConvBlock(nn.Module):
    """Two convolutions with BatchNorm and ReLU, with an optional residual connection."""

    def __init__(self, in_channels: int, out_channels: int, residual: bool = False):
        super().__init__()
        self.residual = residual and (in_channels == out_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # self.bn1 = nn.BatchNorm2d(out_channels)
        self.norm1 = _group_norm(out_channels)  # Instead of batch norm, use group norm
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # self.bn2 = nn.BatchNorm2d(out_channels)
        self.norm2 = _group_norm(out_channels)
        # self.relu = nn.ReLU(inplace=True)
        self.act = nn.GELU()  # GELU instead of ReLU; who even likes relu anymore lol

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        if self.residual:
            x = x + identity
        return self.act(x)


class RelativeL2Loss(nn.Module):
    """Mean per-sample relative L2 error: ||pred - target||_2 / ||target||_2."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = (pred - target).flatten(1).norm(dim=1)
        denom = target.flatten(1).norm(dim=1)
        return (diff / (denom + self.eps)).mean()


class CNNSegmentationHead(TaskHead):
    """A classical CNN decoder head for dense prediction / segmentation.

    Progressively upsamples backbone features back to the input spatial resolution
    using transposed convolutions and ConvBlocks. For example, with upsample_factor=8
    and default settings, the decoder applies three 2x upsample stages:

        (B, 768, 16, 16) -> (B, 256, 32, 32) -> (B, 128, 64, 64)
                          -> (B, 64, 128, 128) -> (``classifier'') (B, 1, 128, 128)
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
            loss_type: "l1" for L1Loss, "rel_l2" for RelativeL2Loss,
                otherwise MSELoss.
        """
        super().__init__()

        assert (
            upsample_factor >= 1 and (upsample_factor & (upsample_factor - 1)) == 0
        ), f"upsample_factor must be a power of 2, got {upsample_factor}"

        # num_upsample_steps = int(
        #    torch.tensor(upsample_factor, dtype=torch.float).log2().item()
        # )
        # num_upsample_steps = upsample_factor.bit_length() - 1 # Apparently this is better; need to test first

        # I've noticed from doing the patch size ablation testing that the decoder head would have to change
        # so this is an adapation
        n_up = upsample_factor.bit_length() - 1  # log2
        if decoder_channels is None:
            decoder_channels = [
                max(num_features >> (i + 1), 64) for i in range(max(n_up, 1))
            ]

        # Spread the 2x steps over the stages, filling from the last stage backwards
        scales = [1] * len(decoder_channels)
        for k in range(n_up):
            scales[-1 - (k % len(decoder_channels))] *= 2
        # e.g. 3 stages: p=2 -> [1,1,2], p=8 -> [2,2,2], p=16 -> [2,2,4], p=32 -> [4,2,4]
        # For example patch size of 2 goes to [B, 256, 64, 64] ->[B, 128, 64, 64]->[B, 64, 128, 128] -> image
        # and patch size of 32 goees ->[B, 256, 16, 16] ->[B, 128, 32, 32]->[B, 64, 128, 128]

        stages, in_ch = [], num_features
        for out_ch, s in zip(decoder_channels, scales):
            stages.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_ch, out_ch, kernel_size=s, stride=s),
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
        if loss_type.lower() == "l1":
            self.criterion = nn.L1Loss()
        elif loss_type.lower() == "rel_l2":
            self.criterion = RelativeL2Loss()
        else:
            self.criterion = nn.MSELoss()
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

        # feats = self.input_norm(feats)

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
