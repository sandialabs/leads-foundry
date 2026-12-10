import torch
from typing import Tuple, Dict, Any

from leads_foundry import Normalizer, TaskPreprocess


class REVin(Normalizer):
    """Per-instance normalization by mean and std (RevIN)."""

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = x.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        return (x - mean) / std, {"revin_mean": mean, "revin_std": std}

    def denormalize(self, x: torch.Tensor, stats: Dict[str, Any]) -> torch.Tensor:
        if "revin_mean" not in stats or "revin_std" not in stats:
            raise KeyError(
                "REVin.denormalize requires 'revin_mean' and 'revin_std' in stats. "
                "Ensure NormalizerPreprocess(REVin()) is in your preprocess pipeline."
            )
        return x * stats["revin_std"] + stats["revin_mean"]


class IQRWithRolloff(Normalizer):
    """IQR normalization with log2 rolloff for large values."""

    def __init__(self, rolloff_iqr: float = 10.0):
        super().__init__()
        self.rolloff_iqr = rolloff_iqr

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        from leads_foundry.utils.mae import iqr_with_rolloff

        return iqr_with_rolloff(x, self.rolloff_iqr), {}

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
