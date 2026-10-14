import torch
from typing import Tuple, Dict, Any, Sequence

from leads_foundry import Normalizer, TaskPreprocess


class StaticFieldNormalizer(Normalizer):
    """
    Per-channel z-score normalization using fixed (dataset-wide) statistics.

    Mathematically the same as `REVin` below, but uses the provided stats.yaml file
    in the data to apply fixed mean/std per channel.

    Expects inputs shaped ``(B, C, ...)`` where the channel dim is dim=1 (works
    for both 2D ``(B, C, H, W)`` and video ``(B, C, T, H, W)`` tensors).

    TODO: think about merging this with REVin at some point
    """

    def __init__(self, mean: Sequence[float], std: Sequence[float], eps: float = 1e-6):
        super().__init__()
        assert len(mean) == len(std), "mean and std must have the same length"
        # Registered as buffers so they move with the module (.to(device)) and are
        # restored from checkpoints, but are not trained.
        # self.mean/self.std are both shape (C,), one per channel
        self.register_buffer("mean", torch.tensor(list(mean), dtype=torch.float32))
        self.register_buffer("std", torch.tensor(list(std), dtype=torch.float32))
        self.eps = eps

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape (C,) stats to broadcast against channel dim 1 of an N-D tensor.
        # e.g. shapes (C,) -> (1, C, H, W) or (1, C, T, H, W) etc
        view = [1, self.mean.numel()] + [1] * (x.ndim - 2)
        return view  # type: ignore[return-value]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        view = self._shape(x)
        mean = self.mean.view(view).to(x.dtype)
        std = self.std.view(view).to(x.dtype).clamp(min=self.eps)
        return (
            (x - mean) / std,
            {},
        )  # We don't pass anything unlike REVin since it's all stored in stats.yaml

    def denormalize(self, x: torch.Tensor, stats: Dict[str, Any]) -> torch.Tensor:
        view = self._shape(x)
        mean = self.mean.view(view).to(x.dtype)
        std = self.std.view(view).to(x.dtype).clamp(min=self.eps)
        return x * std + mean


class REVin(Normalizer):
    """Per-instance normalization by mean and std (RevIN).

    Args:
        spatial_dims: How many trailing axes to pool statistics over. 2 for
            images ``(B, C, H, W)``, 3 for volumes ``(B, C, D, H, W)``. Leaving
            it at 2 for a volume would normalize each depth slice independently
            rather than the volume as a whole.
    """

    def __init__(self, spatial_dims: int = 2):
        super().__init__()
        self.dims = tuple(range(-spatial_dims, 0))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        mean = x.mean(dim=self.dims, keepdim=True)
        std = x.std(dim=self.dims, keepdim=True).clamp(min=1e-6)
        return (x - mean) / std, {"revin_mean": mean, "revin_std": std}

    def denormalize(self, x: torch.Tensor, stats: Dict[str, Any]) -> torch.Tensor:
        if "revin_mean" not in stats or "revin_std" not in stats:
            raise KeyError(
                "REVin.denormalize requires 'revin_mean' and 'revin_std' in stats. "
                "Ensure NormalizerPreprocess(REVin()) is in your preprocess pipeline."
            )
        return x * stats["revin_std"] + stats["revin_mean"]


class IQRWithRolloff(Normalizer):
    """IQR normalization with log2 rolloff for large values.

    Args:
        rolloff_iqr: Threshold above which magnitudes are log2-compressed.
        spatial_dims: How many trailing axes the IQR is pooled over. 2 for
            images, 3 for volumes.
    """

    def __init__(self, rolloff_iqr: float = 10.0, spatial_dims: int = 2):
        super().__init__()
        self.rolloff_iqr = rolloff_iqr
        self.spatial_dims = spatial_dims

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        from leads_foundry.utils.mae import iqr_with_rolloff

        return iqr_with_rolloff(x, self.rolloff_iqr, spatial_dims=self.spatial_dims), {}

    def denormalize(self, x: torch.Tensor, stats: Dict[str, Any]) -> torch.Tensor:
        return x  # IQR rolloff is not invertible; identity for backward compatibility


class NormalizerPreprocess(TaskPreprocess):
    """TaskPreprocess that applies a Normalizer and passes stats into the aux dict."""

    def __init__(self, normalizer: Normalizer):
        super().__init__()
        self.normalizer = normalizer

    def forward(self, x: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, Dict[str, Any]]:
        normed, stats = self.normalizer(x)
        return normed, {**kwargs, **stats}
