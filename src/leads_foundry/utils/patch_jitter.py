"""Patch jittering adapted from Walrus (arXiv 2511.15684).

Walrus source: walrus/models/shared_utils/patch_jitterers.py
Original class: PatchJittererBoundaryPad (periodic-BC path only, 2D spatial).

For periodic boundaries, jittering reduces to a random cyclic roll in H and W
before the patch embedding, inverted after un-patching.  The expected output of
(roll -> patch-embed -> un-patch -> un-roll) is the alias-free result (Cauchy
integral theorem; see Section 3.2 of the Walrus paper).
"""

from typing import Tuple

import torch
import torch.nn as nn


class PeriodicPatchJitterer(nn.Module):
    """Patch jitterer for purely periodic-BC spatial fields.

    Adapted from Walrus's PatchJittererBoundaryPad (periodic path only).
    Accepts any tensor whose last two dimensions are H and W.

    Args:
        patch_size: Spatial patch size (same for H and W).
        jitter_patches: When False, forward() is identity and unjitter() is a no-op.
    """

    def __init__(self, patch_size: int, jitter_patches: bool = True):
        super().__init__()
        self.patch_size = patch_size
        self.jitter_patches = jitter_patches

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        if not self.jitter_patches:
            return x, {}
        # Roll range from Walrus PatchJittererBoundaryPad line 339:
        # randint(-(half-1), half) per spatial dim, where half = patch_size // 2.
        half = self.patch_size // 2
        s_h = int(torch.randint(-(half - 1), half, (1,)).item())
        s_w = int(torch.randint(-(half - 1), half, (1,)).item())
        x = torch.roll(x, shifts=(s_h, s_w), dims=(-2, -1))
        return x, {"rolls": (s_h, s_w)}

    def unjitter(self, x: torch.Tensor, jitter_info: dict) -> torch.Tensor:
        if not self.jitter_patches or not jitter_info:
            return x
        s_h, s_w = jitter_info["rolls"]
        return torch.roll(x, shifts=(-s_h, -s_w), dims=(-2, -1))
