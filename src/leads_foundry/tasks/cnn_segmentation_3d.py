"""
Volumetric counterpart of ``tasks/cnn_segmentation.py``.

Same progressive-upsampling decoder, with Conv3d/ConvTranspose3d/BatchNorm3d in
place of their 2D versions, and the token-sequence reshape keyed on the
``(Tg, Hg, Wg)`` token grid that :class:`~leads_foundry.backbones.video_vit.VideoViTBackbone`
reports instead of the 2D ``(H, W)``.

Memory, not compute, is the binding constraint in 3D: the final full-resolution
decoder stage dominates. At 128^3 with ``decoder_channels=[256,128,64,32]`` the
32-channel 128^3 stage is 67M floats and appears several times across a ConvBlock
for the backward pass, putting the head at roughly 1.5-2 GiB/sample. Halving the
channel list to ``[128,64,32,16]`` roughly halves that if a larger batch is
wanted.
"""

import torch
import torch.nn as nn

from leads_foundry import Normalizer, TaskHead
from leads_foundry.tasks.cnn_segmentation import RelativeL2Loss


class ConvBlock3D(nn.Module):
    """Two 3D convolutions with BatchNorm and ReLU, with an optional residual connection."""

    def __init__(self, in_channels: int, out_channels: int, residual: bool = False):
        super().__init__()
        self.residual = residual and (in_channels == out_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        if self.residual:
            x = x + identity
        return self.relu(x)


class CNNSegmentationHead3D(TaskHead):
    """CNN decoder head for dense volumetric prediction.

    Progressively upsamples backbone tokens back to the input resolution. With
    ``upsample_factor=16`` and a 128^3 input tokenized at ``patch_size=16``:

        (B, 768, 8, 8, 8) -> (B, 256, 16^3) -> (B, 128, 32^3)
                          -> (B, 64, 64^3)  -> (B, 32, 128^3) -> (B, 1, 128^3)
    """

    def __init__(
        self,
        num_features: int,
        num_output_classes: int = 1,
        upsample_factor: int = 16,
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
                16 for a 128^3 volume tokenized with patch_size=16.
            decoder_channels: Channel sizes for each decoder stage. Length must
                match the number of 2x upsample steps (log2(upsample_factor)).
                If None, defaults to halving channels at each stage.
            residual: Whether to use residual connections in ConvBlocks.
            dropout: Dropout probability between decoder stages.
            loss_type: "l1" for L1Loss, "rel_l2" for RelativeL2Loss,
                otherwise MSELoss.
            normalizer: Optional normalizer for denormalizing head output.
        """
        super().__init__()

        assert (
            upsample_factor >= 1 and (upsample_factor & (upsample_factor - 1)) == 0
        ), f"upsample_factor must be a power of 2, got {upsample_factor}"

        num_upsample_steps = int(
            torch.tensor(upsample_factor, dtype=torch.float).log2().item()
        )

        if decoder_channels is None:
            # Default: halve channels at each stage, with a minimum of 32. Lower
            # floor than the 2D head's 64 because a full-resolution 3D stage
            # costs N times as much memory.
            decoder_channels = []
            ch = num_features
            for _ in range(num_upsample_steps):
                ch = max(ch // 2, 32)
                decoder_channels.append(ch)

        assert len(decoder_channels) == num_upsample_steps, (
            f"decoder_channels length ({len(decoder_channels)}) must match "
            f"number of upsample steps ({num_upsample_steps})"
        )

        self.input_norm = nn.BatchNorm3d(num_features, affine=False)

        stages = []
        in_ch = num_features
        for out_ch in decoder_channels:
            stages.append(
                nn.Sequential(
                    nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2),
                    nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
                    ConvBlock3D(out_ch, out_ch, residual=residual),
                )
            )
            in_ch = out_ch
        self.decoder = nn.ModuleList(stages)

        self.classifier = nn.Conv3d(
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
            feats: Either (B, S, D) sequence tensor or (B, C, D, H, W) volume.
            kwargs: Should contain 'Tg', 'Hg' and 'Wg' if feats is a sequence.
                VideoViTBackbone puts them there.
        """
        if feats.ndim == 3:
            B, S, D = feats.shape
            Tg = kwargs.get("Tg")
            Hg = kwargs.get("Hg")
            Wg = kwargs.get("Wg")
            assert Tg is not None and Hg is not None and Wg is not None, (
                "Tg, Hg and Wg must be provided in kwargs when input is sequence "
                "format (VideoViTBackbone reports them)"
            )
            assert Tg * Hg * Wg == S, (
                f"Token grid Tg={Tg}, Hg={Hg}, Wg={Wg} doesn't match sequence length S={S}"
            )
            # Token order is grid-major, matching the Conv3d flatten in
            # VideoViTBackbone, so this reshape is the exact inverse.
            feats = feats.permute(0, 2, 1).reshape(B, D, Tg, Hg, Wg)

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
