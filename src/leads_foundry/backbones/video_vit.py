"""
VideoMAE-style spatiotemporal ViT backbone.

Same as vit.py but swaps out the input embedding

Input:  ``(B, C, T, H, W)``
Output: ``(tokens, aux)`` where tokens are ``(B, N, D)`` (or the visible subset
        when ``idx_encode`` is provided) and ``aux`` carries the token grid
        dimensions ``Tg, Hg, Wg``.
"""

from typing import Tuple, Union

import torch
import torch.nn as nn
from lightly.models import utils as lightly_utils
from timm.models.vision_transformer import VisionTransformer

from leads_foundry import Backbone, Output


def _pair(v: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    return (v, v) if isinstance(v, int) else tuple(v)


class VideoViTBackbone(Backbone):
    """Spatiotemporal ViT with tubelet embedding and MAE masking support.

    We disregard the NLC for a uniform shape

    Args:
        in_chans: Number of input field channels (4 for shear_flow).
        img_size: Spatial size ``(H, W)`` (supports rectangular, e.g. (256, 512)).
        patch_size: Spatial patch size (must divide H and W).
        clip_len: Number of input frames T.
        t_patch_size: Temporal tubelet size (must divide clip_len).
        embed_dim: Token embedding dimension.
        depth: Number of transformer blocks.
        num_heads: Number of attention heads.
        num_register_tokens: Learnable register tokens prepended to the sequence.
    """

    def __init__(
        self,
        in_chans: int = 4,
        img_size: Union[int, Tuple[int, int]] = (256, 512),
        patch_size: int = 16,
        clip_len: int = 8,
        t_patch_size: int = 1,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_register_tokens: int = 0,
    ):
        super().__init__()
        H, W = _pair(img_size)
        assert H % patch_size == 0 and W % patch_size == 0, (
            "patch_size must divide both spatial dimensions"
        )
        assert clip_len % t_patch_size == 0, "t_patch_size must divide clip_len"

        self.in_chans = in_chans
        self.patch_size = patch_size
        self.t_patch_size = t_patch_size
        self.embed_dim = embed_dim

        # Token grid dimensions. (Tokenize H, W and t_patch_size) (e.g. we don't patch time step)
        self.max_Tg = (
            clip_len // t_patch_size
        )  # capacity; actual Tg in forward may be <= this
        self.Hg = H // patch_size
        self.Wg = W // patch_size
        self.num_tokens = self.max_Tg * self.Hg * self.Wg

        # Patch embedding; uses a trainable CNN to embed physical space to latent space
        # TODO: think about shifting this to a separate tokenizer
        self.patch_embed = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(t_patch_size, patch_size, patch_size),
            stride=(
                t_patch_size,
                patch_size,
                patch_size,
            ),  # Key to make this skip over the correct tokens
        )

        # Learnable spatiotemporal positional embedding
        # TODO: this feels very bad for autoregression downstream.
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # The 2D patch_embed / pos_embed that timm builds are unused here, so we
        # prune them to keep the state_dict clean and avoid DDP unused-parameter
        # complaints.
        # Same as 2D case
        vit = VisionTransformer(
            img_size=H,  # Turns out it really doesn't matter the size, since we do
            # our own emebdding/patchification.
            # In theory, we can just write our own self-attention
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            class_token=False,
            no_embed_class=True,
            global_pool="",
            num_classes=0,  # avoids a dead Linear(embed_dim, 1000) head that DDP flags
        )
        del vit.patch_embed
        vit.pos_embed = None  # de-registers the unused 2D positional parameter
        self.vit = vit

        # ViT generally want register tokens to have "working space" but there's a lot of tokens here
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
            if num_register_tokens > 0
            else None
        )

    def forward(self, x: torch.Tensor, **kwargs) -> Output:
        assert x.ndim == 5, f"expected (B, C, T, H, W), got {tuple(x.shape)}"
        B = x.shape[0]
        idx_encode = kwargs.get("idx_encode", None)

        # Tubelet embed -> (B, D, Tg, Hg, Wg) -> (B, N, D), temporal-major order.
        x = self.patch_embed(x)
        Tg, Hg, Wg = x.shape[2:]
        assert (Hg, Wg) == (self.Hg, self.Wg), (
            f"spatial token grid {(Hg, Wg)} != backbone grid {(self.Hg, self.Wg)}; "
            "img_size/patch_size must match the pretrained backbone"
        )
        assert Tg <= self.max_Tg, (
            f"input yields {Tg} temporal token positions but the backbone was built "
            f"for {self.max_Tg} (clip_len // t_patch_size); rebuild with a larger clip_len"
        )
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)

        # Positional embedding added to ALL tokens before masking. Tokens are
        # temporal-major (t * Hg*Wg + s), so the first Tg*Hg*Wg rows are exactly
        # temporal positions 0..Tg-1 -- a clip shorter than clip_len (e.g. the AR
        # context) reuses the matching prefix of the learned positions.
        x = x + self.pos_embed[:, : Tg * Hg * Wg]

        # MAE masking: keep only visible tokens.
        if idx_encode is not None:
            x = lightly_utils.get_at_index(x, idx_encode)

        x = self.vit.pos_drop(x)

        # Prepend register tokens and optional physics condition tokens.
        prefix = []
        if self.register_tokens is not None:
            prefix.append(self.register_tokens.expand(B, -1, -1))
        cond_tokens = kwargs.get("cond_tokens", None)
        if cond_tokens is not None:
            prefix.append(cond_tokens)
        n_prefix = sum(p.shape[1] for p in prefix)
        if prefix:
            x = torch.cat(prefix + [x], dim=1)

        x = self.vit.blocks(x)
        x = self.vit.norm(x)

        if n_prefix > 0:
            x = x[:, n_prefix:]

        return x, {**kwargs, "Tg": Tg, "Hg": Hg, "Wg": Wg}
