import torch
import torch.nn as nn
from lightly.models import utils as lightly_utils
from timm.models.vision_transformer import VisionTransformer

from leads_foundry import Backbone, Output


class ViTBackbone(Backbone):
    """Standard ViT backbone (timm) with MAE-style masked-token support.

    Args:
        in_chans: Number of input image channels.
        img_size: Spatial size of the (square) input image.
        patch_size: Size of each patch (must divide img_size evenly).
        embed_dim: Token embedding dimension.
        depth: Number of transformer blocks.
        num_heads: Number of self-attention heads (embed_dim must be divisible by num_heads).
        num_register_tokens: Number of learnable register tokens prepended to the sequence.
        return_nlc: If True, return (B, N, D); if False, reshape to (B, D, H', W').
    """

    def __init__(
        self,
        in_chans: int = 1,
        img_size: int = 128,
        patch_size: int = 8,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_register_tokens: int = 0,
        return_nlc: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.return_nlc = return_nlc

        self.vit = VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            class_token=False,  # no CLS token
            no_embed_class=True,  # pos_embed shape matches patch count only: (1, N, D)
            global_pool="",  # return all tokens, not just pool
        )

        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
            if num_register_tokens > 0
            else None
        )

    def forward(self, x: torch.Tensor, **kwargs) -> Output:
        B, C, H, W = x.shape
        idx_encode = kwargs.get("idx_encode", None)

        # Due to the MAE, we can't just call self.vit(x); have to break it apart

        # Patch embed → (B, N, D)
        x = self.vit.patch_embed(x)

        # Add positional embeddings to ALL patches before masking
        x = x + self.vit.pos_embed

        # MAE masking: drop tokens not in idx_encode
        if idx_encode is not None:
            x = lightly_utils.get_at_index(x, idx_encode)

        # Dropout
        x = self.vit.pos_drop(x)

        # Prepend register tokens
        if self.register_tokens is not None:
            # (1, num_register_tokens, D) .expand -> (B, num_register_tokens, D)
            # cat -> (B, num_register_tokens + N, D)
            x = torch.cat([self.register_tokens.expand(B, -1, -1), x], dim=1)

        # Transformer blocks + layer norm
        x = self.vit.blocks(x)
        x = self.vit.norm(x)  # Just a final layer norm

        # Strip register tokens
        if self.register_tokens is not None:  # Default zero/none
            x = x[:, self.register_tokens.shape[1] :, :]

        # Optionally reshape to spatial format (only valid when no masking applied)
        if not self.return_nlc:
            # TODO: where/why do we need this?
            x = x.permute(0, 2, 1).reshape(
                B, self.embed_dim, H // self.patch_size, W // self.patch_size
            )

        # The output is just (B, len(idx_encode), D) or just the length
        return x, {**kwargs, "H": H // self.patch_size, "W": W // self.patch_size}
