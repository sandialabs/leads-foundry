import warnings
from .vit import ViTBackbone

# Maps old EliseNet kwargs to ViTBackbone kwargs.
# Old params with no equivalent (num_linear_heads, num_window_heads,
# pos_embed_type, window_size, use_lpi) are silently dropped.
# There are just parameters that cannot be translated to standard ViT from old EliseNet
_ELISENET_RENAMES = {
    "num_input_channels": "in_chans",
    "input_img_size": "img_size",
    "num_xca_heads": "num_heads",
}
_ELISENET_DROPPED = {
    "num_linear_heads",
    "num_window_heads",
    "pos_embed_type",
    "window_size",
    "use_lpi",
}


class EliseNet(ViTBackbone):
    """Deprecated. Use ViTBackbone instead."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "\n"
            "==================== DEPRECATION WARNING ====================\n"
            "EliseNet is DEPRECATED and will be removed in a future release.\n"
            "Use 'leads_foundry.backbones.vit.ViTBackbone' instead.\n"
            "============================================================",
            FutureWarning,
            stacklevel=2,
        )
        for old, new in _ELISENET_RENAMES.items():
            if old in kwargs:
                kwargs[new] = kwargs.pop(old)
        for dropped in _ELISENET_DROPPED:
            kwargs.pop(dropped, None)
        super().__init__(*args, **kwargs)

