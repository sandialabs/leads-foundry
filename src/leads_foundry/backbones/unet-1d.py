import torch
import torch.nn as nn
from torch import Tensor
from leads_foundry import Backbone


class _DownBlock(nn.Module):
    """Downsample sequence length by 2x, then apply a transformer encoder layer."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        # stride-2 conv along the sequence axis; kernel=2 so no overlap at half-res
        self.downsample = nn.Conv1d(d_model, d_model, kernel_size=2, stride=2)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, S, D)
        x = self.downsample(x.transpose(1, 2)).transpose(1, 2)  # (B, S/2, D)
        return self.transformer(x)


class _UpBlock(nn.Module):
    """Upsample sequence length by 2x, fuse skip connection, then transformer layer."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        # transposed conv is the learned inverse of the strided conv above
        self.upsample = nn.ConvTranspose1d(d_model, d_model, kernel_size=2, stride=2)
        # project the concatenated skip + upsampled features back to d_model
        self.skip_proj = nn.Linear(2 * d_model, d_model)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        # x: (B, S/2, D), skip: (B, S, D)
        x = self.upsample(x.transpose(1, 2)).transpose(1, 2)  # (B, S, D)
        # trim or pad in case S was odd at the corresponding down-stage
        if x.size(1) != skip.size(1):
            x = x[:, : skip.size(1), :]
        x = self.skip_proj(torch.cat([x, skip], dim=-1))  # (B, S, D)
        return self.transformer(x)


class UNetBackbone(Backbone):
    """Hierarchical U-Net transformer: encoder-decoder over sequence resolution
    with skip connections.

    Architecture (for depth=3):
        input  ->  down0  ->  down1  ->  down2  (bottleneck)
                     |          |          |
                   skip0      skip1       |
                     |          |          v
                   up0   <-   up1   <-  bottleneck_xfm

    Sequence length is halved at each down-stage, so the input length S must be
    divisible by 2^depth.  d_model is constant at every level.

    Args:
        d_model:         Model / embedding dimension.
        nhead:           Number of attention heads (must divide d_model).
        depth:           Number of down/up stages.  Bottleneck sits at the
                         coarsest resolution.  Default 3 gives 8x compression.
        dim_feedforward: FFN hidden dim inside each transformer layer.
        dropout:         Dropout rate.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        depth: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.depth = depth

        block_kwargs = dict(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        self.down_blocks = nn.ModuleList(
            [_DownBlock(**block_kwargs) for _ in range(depth)]
        )

        # bottleneck: one transformer layer at the coarsest resolution
        self.bottleneck = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.up_blocks = nn.ModuleList([_UpBlock(**block_kwargs) for _ in range(depth)])

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, **kwargs):
        """
        Args:
            x: (B, S, d_model)  — S must be divisible by 2^depth.
        Returns:
            (B, S, d_model), kwargs
        """
        # --- encoder: collect skip connections (pre-downsample activations) ---
        skips: list[Tensor] = []
        h = x
        for down in self.down_blocks:
            skips.append(h)  # save full-resolution input to this stage
            h = down(h)  # downsample + transform

        # --- bottleneck ---
        h = self.bottleneck(h)

        # --- decoder: fuse skips in reverse order ---
        for up, skip in zip(self.up_blocks, reversed(skips)):
            h = up(h, skip)

        return self.norm(h), kwargs
