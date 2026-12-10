import torch
import torch.nn as nn
from timm.models.swin_transformer import SwinTransformer
from leads_foundry import Backbone, Output

# This is untested


class SwinNet(Backbone):
    """SWIN Transformer backbone wrapper.

    Args:
        num_input_channels: Number of input image channels
        input_img_size: Input image size (assumed square)
        embed_dim: Embedding dimension (base number of channels)
        depths: Number of blocks in each stage (e.g., [2, 2, 6, 2])
        num_heads: Number of attention heads in each stage (e.g., [3, 6, 12, 24])
        window_size: Window size for shifted window attention
        patch_size: Size of image patches
        mlp_ratio: MLP hidden dimension expansion ratio
        drop_rate: Dropout rate
        attn_drop_rate: Attention dropout rate
        drop_path_rate: Stochastic depth rate
        return_nlc: If True, return (B, L, C) format; otherwise (B, C, H, W)
    """

    def __init__(
        self,
        num_input_channels: int,
        input_img_size: int = 256,
        embed_dim: int = 96,
        depths: list[int] = [2, 2, 6, 2],
        num_heads: list[int] = [3, 6, 12, 24],
        window_size: int = 8,
        patch_size: int = 4,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        return_nlc: bool = True,
    ):
        super().__init__()

        self._num_input_channels = num_input_channels
        self._patch_size = patch_size
        self.return_nlc = return_nlc

        # Calculate output dimension (last stage)
        self._num_features = embed_dim * (2 ** (len(depths) - 1))
        self.embed_dim = embed_dim

        # Create SWIN model using timm
        self._model = SwinTransformer(
            img_size=input_img_size,
            patch_size=patch_size,
            in_chans=num_input_channels,
            num_classes=0,  # No classification head
            embed_dim=embed_dim,
            depths=tuple(depths),
            num_heads=tuple(num_heads),
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=nn.LayerNorm,
        )

        # Calculate final spatial dimensions
        total_downsample = patch_size * (2 ** (len(depths) - 1))
        self._output_spatial_size = input_img_size // total_downsample

        print(
            f"Building SWIN Transformer with "
            f"depths: {depths}, "
            f"num_heads: {num_heads}, "
            f"Input channels: {num_input_channels}, "
            f"Embed dim: {embed_dim}, "
            f"Output features: {self._num_features}"
        )

    def forward(self, x: torch.Tensor, **kwargs) -> Output:
        """Forward pass through the SWIN backbone.

        Args:
            x: Input tensor (B, C, H, W)
            **kwargs: Optional arguments including:
                idx_encode: Indices for patches which attention sees (for MAE pretraining)

        Returns:
            Output tensor and auxiliary data dictionary
        """
        N, _, H, W = x.shape
        idx_encode = kwargs.get("idx_encode", None)

        if idx_encode is not None:
            # Handle MAE-style masking
            # SWIN doesn't natively support this, so we'll work around it
            x = self._forward_with_masking(x, idx_encode)
        else:
            # Standard forward pass
            x = self._model.forward_features(x)
            # Output shape: (B, H/patch_size/8, W/patch_size/8, C)

        if self.return_nlc:
            # Convert spatial to sequence format (B, H, W, C) -> (B, L, C)
            if x.dim() == 4:
                B, H, W, C = x.shape
                x = x.reshape(B, H * W, C)
            return x, kwargs

        # Convert to (B, C, H, W) format
        if x.dim() == 3:
            # (B, L, C) -> (B, H, W, C)
            B, L, C = x.shape
            H = W = int(L**0.5)
            x = x.reshape(B, H, W, C)

        # (B, H, W, C) -> (B, C, H, W)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x, kwargs

    def _forward_with_masking(
        self, x: torch.Tensor, idx_encode: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass with MAE-style token masking.

        This is a workaround since SWIN doesn't natively support masking.
        We patch embed, mask, then process through the stages.

        Args:
            x: Input tensor (B, C, H, W)
            idx_encode: Indices of tokens to keep (B, num_keep)

        Returns:
            Masked features (B, num_keep, C)
        """
        B, C, H, W = x.shape

        # Patch embedding
        x = self._model.patch_embed(x)
        # x shape: (B, H/patch_size * W/patch_size, embed_dim)

        # Apply masking
        B, L, C = x.shape
        x_masked = torch.zeros(
            (B, idx_encode.shape[1], C), device=x.device, dtype=x.dtype
        )
        for b in range(B):
            x_masked[b] = x[b, idx_encode[b], :]

        # Process through stages
        # Note: This is approximate since SWIN's hierarchical structure
        # doesn't naturally support arbitrary masking patterns
        x_masked = x_masked.reshape(B, -1, C)  # Keep in sequence format

        # Apply positional embedding dropout
        x_masked = self._model.pos_drop(x_masked)

        # For simplicity with masking, we'll just process through norm
        # In a full implementation, you'd need to handle the hierarchical stages
        x_masked = self._model.norm(x_masked)

        return x_masked

    @property
    def num_input_channels(self) -> int:
        return self._num_input_channels

    @property
    def num_output_channels(self) -> int:
        return self._num_features

    @property
    def downsample_factor(self) -> int:
        """Total downsampling factor of the network."""
        return self._patch_size * (2 ** (len(self._model.layers) - 1))
