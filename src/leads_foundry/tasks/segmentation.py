import torch
import torch.nn as nn
from leads_foundry import TaskHead


def compute_shuffle_channels(min_channels: int, upsample_factor: int) -> int:
    """Compute the number of channels needed to ShuffleUpscale by a certain factor
    The PixelShuffle layer requires the number of channels to be a multiple of the
    upsampling factor. Compute the next multiple larger than a given number of channels"""
    factor_squared = upsample_factor**2
    if min_channels % factor_squared == 0:
        return min_channels
    return ((min_channels // factor_squared) + 1) * factor_squared


class ShuffleUpscaler(nn.Module):
    """Upscales a feature map using PixelShuffle"""

    def __init__(
        self,
        in_chans: int = 96,
        out_chans: int = 24,
        upsample_factor: int = 2,
        kernel_size=3,
    ):
        super().__init__()
        padding = int((kernel_size - 1) // 2)
        shuffle_channels = compute_shuffle_channels(in_chans, upsample_factor)
        self.layers = nn.Sequential(
            nn.Conv2d(in_chans, shuffle_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(shuffle_channels),
            nn.ReLU(True),
            nn.PixelShuffle(upsample_factor),
            nn.Conv2d(
                shuffle_channels // (upsample_factor**2),
                out_chans,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            ),
            nn.BatchNorm2d(out_chans),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.layers(x)


class SegmentationHead(TaskHead):
    def __init__(
        self,
        num_features: int,
        num_output_classes: int = 1,
        upsample_factor: int = 1,
        embed_dim: int = 128,
        upsampler: str = "shuffle",
        upsampler_args: dict | None = None,
        loss_type: str = "l1",
    ):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, affine=False)

        upsampler_args = upsampler_args or dict()
        if upsample_factor == 1:
            self.feature_embed = nn.Conv2d(num_features, embed_dim, kernel_size=1)
        else:
            if upsampler.lower() == "shuffle":
                self.feature_embed = ShuffleUpscaler(
                    in_chans=num_features,
                    out_chans=embed_dim,
                    upsample_factor=upsample_factor,
                    **upsampler_args,
                )
            else:
                raise NotImplementedError(f"{upsampler} is not a supported upsampler.")

        self.linear_classifier = nn.Conv2d(embed_dim, num_output_classes, kernel_size=1)
        self.criterion = nn.L1Loss() if loss_type.lower() == "l1" else nn.MSELoss()

    def forward(self, feats: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            feats: Either (B, S, D) sequence tensor or (B, C, H, W) spatial tensor
            kwargs: Should contain 'H' and 'W' if feats is a sequence
        """
        # Check if input is sequence format (B, S, D) and reshape to spatial (B, D, H, W)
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

            # Reshape: (B, S, D) -> (B, D, S) -> (B, D, H, W)
            feats = feats.permute(0, 2, 1).reshape(B, D, H, W)
        # Now feats is guaranteed to be (B, C, H, W)
        feats = self.batchnorm(feats)
        feats = nn.functional.relu(self.feature_embed(feats))
        return self.linear_classifier(feats)

    def loss(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.criterion(output, target)
        return loss
