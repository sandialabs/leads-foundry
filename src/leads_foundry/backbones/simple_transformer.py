import torch.nn as nn
from torch import Tensor

from leads_foundry import Backbone


class SimpleBackbone(Backbone):
    """Minimal transformer backbone for testing."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, **kwargs):
        """
        Args:
            x: (B, S, d_model) input tokens

        Returns:
            (B, S, d_model) output tokens
        """
        return self.norm(self.encoder(x)), kwargs
