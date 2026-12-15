"""Backbone-free smoke test for VideoMAEVisualizationCallback plotting.

Builds a synthetic ground-truth clip with clear peaks/troughs, fabricates a
"perfect" norm_pix prediction (= per-patch-normalized GT, what an ideal head
would emit), and drives the callback's pure-plotting path directly. Verifies:
  (1) with norm_pix inversion, a perfect prediction reproduces the field exactly
      at masked patches (numerical), and
  (2) the figure renders (visual).
No Lightning, no backbone, no data.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

from leads_foundry.callbacks.video_mae_plot import VideoMAEVisualizationCallback
from leads_foundry.tasks.video_mae import VideoMAEHead, video_patchify

C, T, H, W = 4, 4, 32, 32
p, t = 16, 1
Tg, Hg, Wg = T // t, H // p, W // p
N = Tg * Hg * Wg
CH = 1  # channel to plot

torch.manual_seed(0)

# --- synthetic normalized GT field: smooth waves + a sharp gaussian "peak" ---
ys, xs = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
clip = torch.zeros(C, T, H, W)
for c in range(C):
    for ti in range(T):
        wave = torch.sin(2 * np.pi * (2 + c) * xs + 0.4 * ti) * torch.cos(
            2 * np.pi * (1 + c) * ys
        )
        bump = 3.0 * torch.exp(
            -(((xs - 0.5) ** 2 + (ys - 0.5) ** 2) / 0.003)
        )  # sharp peak
        clip[c, ti] = wave + bump

# --- mask half the tokens ---
perm = torch.randperm(N)
idx_decode = perm[: N // 2].sort().values  # masked token indices

# --- fabricate a "perfect" norm_pix prediction for the masked patches ---
head = VideoMAEHead(
    num_tokens=N,
    in_chans=C,
    patch_size=p,
    t_patch_size=t,
    embed_dim=8,
    decoder_dim=8,
    decoder_depth=1,
    decoder_heads=2,
    norm_pix_loss=True,
)
target_full = video_patchify(clip.unsqueeze(0), t, p)[0]  # (N, patch_dim)
target_masked = target_full[idx_decode]  # (n_masked, patch_dim)
pred_perfect = head._normalize_target(target_masked.unsqueeze(0))[
    0
]  # per-patch normalized

cb = VideoMAEVisualizationCallback(
    patch_size=p, t_patch_size=t, channel=CH, channel_name="tracer", num_frames=T
)

# (1) numerical: perfect pred + inversion == GT at masked patches
orig, masked, full = cb._reconstruct(clip, idx_decode, pred_perfect, norm_pix=True)
err = np.abs(full - orig).max()
print(f"perfect-pred reconstruction max|full-orig| = {err:.2e} (expect ~0)")
assert err < 1e-4, "inversion did not reproduce GT at masked patches"

# sanity: without inversion the perfect (normalized) pred should NOT match GT
_, _, full_raw = cb._reconstruct(clip, idx_decode, pred_perfect, norm_pix=False)
print(
    f"same pred, no inversion  max|full-orig| = {np.abs(full_raw - orig).max():.2e} (expect large)"
)

# (2) visual: realistic-looking pred (perfect + noise), render + save
pred_noisy = pred_perfect + 0.15 * torch.randn_like(pred_perfect)
fig = cb._create_figure(clip, idx_decode, pred_noisy, step=0, norm_pix=True)
out = os.path.join(os.path.dirname(__file__), "smoke_plot.png")
fig.savefig(out, dpi=110, bbox_inches="tight")
print(f"saved figure -> {out}")
print("OK")
