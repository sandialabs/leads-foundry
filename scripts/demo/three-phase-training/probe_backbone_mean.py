"""Probe whether the frozen phase-1 backbone exposes the global mean.

Distilled from explore_3d_backbone.ipynb, basic test only: encode the
IQR-normalized forcing with the pretrained VideoViT encoder, mean-pool the
tokens, and train an MLP head to regress the integral of the normalized field
(== its mean * (2*pi)^3). val mse/var near 1 means the probe does no better
than predicting the mean target.
"""

import torch
import torch.nn as nn

from leads_foundry.backbones.video_vit import VideoViTBackbone
from leads_foundry.datasets.steady_state_3d import SteadyState3DDataModule
from leads_foundry.utils.normalizer import IQRWithRolloff

CKPT = "logs/steady3d_asym/version_0/checkpoints/last.ckpt"
STEPS = 10000
device = "cuda:0" if torch.cuda.is_available() else "cpu"

dm = SteadyState3DDataModule(grid_size=128, family="sincos", batch_size=64)
dm.setup()

normalizer = IQRWithRolloff(spatial_dims=3)

# same architecture as every steady3d_pretrain*.yaml
backbone = VideoViTBackbone(
    in_chans=1,
    img_size=128,
    patch_size=16,
    clip_len=128,  # the third spatial axis
    t_patch_size=16,
    embed_dim=768,
    depth=12,
    num_heads=12,
    num_register_tokens=8,
)
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
state = {
    k.split("backbone.")[1]: v
    for k, v in ckpt["state_dict"].items()
    if k.startswith("backbone.")
}
backbone.load_state_dict(state, strict=True)
backbone = backbone.to(device).eval()
backbone.requires_grad_(False)
print(f"loaded {len(state)} encoder tensors from step {ckpt.get('global_step')}")


def forcing_integral_loader():
    """Yields the raw forcing and the integral of its normalized version."""
    V = (2 * torch.pi) ** 3
    for b in dm.train_dataloader():
        b = {k: v.to(device) for k, v in b.items()}
        b = dm.on_after_batch_transfer(b)
        f = b["forcing"]
        target = normalizer(f)[0].mean(dim=(1, 2, 3, 4)) * V
        yield {"forcing": f, "integral": target}


class LinearProbe(nn.Module):
    def __init__(self, embed_dim=768, hidden=1024):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens):
        return self.mlp(tokens.mean(dim=1))


head = LinearProbe().to(device)
opt = torch.optim.Adam(head.parameters(), lr=3e-4)

val = next(iter(forcing_integral_loader()))
with torch.no_grad():
    val_tokens, _ = backbone(normalizer(val["forcing"])[0])
val_y = val["integral"]
val_baseline = val_y.var().item()

for step, b in enumerate(forcing_integral_loader()):
    x, _ = normalizer(b["forcing"])
    with torch.no_grad():
        tokens, _ = backbone(x)
    pred = head(tokens).squeeze(-1)  # (B,)
    loss = nn.functional.mse_loss(pred, b["integral"])

    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        with torch.no_grad():
            val_mse = nn.functional.mse_loss(head(val_tokens).squeeze(-1), val_y).item()
        print(
            f"step {step:4d}  mse {loss.item():.4f}"
            f"  val mse/var {val_mse / val_baseline:.3f}"
        )
    if step >= STEPS:
        break
