"""Dataset-level relative L2 for the phase-2 (3D) finetune arms.

The logged val/rel_l2_error is a single plotting sample and is not usable as a
headline number, so recompute it over a whole split here. Each arm is scored on
the sincos test split (in distribution) and the poly test split (OOD); neither
was trained or validated against.
"""

import json

import torch

from leads_foundry.backbones.video_vit import VideoViTBackbone
from leads_foundry.datasets.steady_state_3d import SteadyState3DDataModule
from leads_foundry.tasks.allen_cahn_head_3d import AllenCahnHead3D
from leads_foundry.tasks.mae_model import ACFinetune
from leads_foundry.utils.normalizer import IQRWithRolloff, NormalizerPreprocess

RUNS = [
    "ft_sincos_from_sincos",
    "ft_sincos_from_poly",
    "ft_sincos_from_mixed",
    "ft_sincos_scratch",
]
FAMILIES = ["sincos", "poly"]
DEVICE = "cuda:6"
BATCH_SIZE = 16
NUM_SAMPLES = 512


def build_model() -> ACFinetune:
    """Must match steady3d_finetune.yaml exactly for load_state_dict to succeed."""
    return ACFinetune(
        preprocess_first=True,
        preprocess=NormalizerPreprocess(IQRWithRolloff(spatial_dims=3)),
        taskhead=AllenCahnHead3D(
            num_features=768,
            loss_type="MSELoss",
            upsample_factor=16,
            decoder_channels=[256, 128, 64, 32],
            residual=True,
            dropout=0.1,
            physics_weight=0.0,
            grid_size=128,
            domain_length=2 * torch.pi,
        ),
        backbone=VideoViTBackbone(
            in_chans=1,
            img_size=128,
            patch_size=16,
            clip_len=128,
            t_patch_size=16,
            embed_dim=768,
            depth=12,
            num_heads=12,
            num_register_tokens=8,
        ),
    )


@torch.no_grad()
def eval_rel_l2(model, dm, device):
    total, n = 0.0, 0
    for batch in dm.test_dataloader():
        batch = {k: v.to(device) for k, v in batch.items()}
        # Normally the Trainer calls this; outside one it has to be explicit.
        batch = dm.on_after_batch_transfer(batch, 0)
        pred = model.forward(batch["forcing"])[0]
        sol = batch["solution"]
        diff = (pred - sol).flatten(1).norm(dim=1)
        denom = sol.flatten(1).norm(dim=1)
        total += (diff / denom).sum().item()
        n += sol.shape[0]
    return total / n, n


if __name__ == "__main__":
    from pathlib import Path

    model = build_model().to(DEVICE).eval()

    datamodules = {}
    for family in FAMILIES:
        dm = SteadyState3DDataModule(
            grid_size=128,
            family=family,
            batch_size=BATCH_SIZE,
            num_val_samples=NUM_SAMPLES,
            skip_solution=False,
        )
        dm.setup("test")
        datamodules[family] = dm

    results = {}
    for run in RUNS:
        ckpt_path = Path(f"logs/steady3d_finetune/{run}/checkpoints/last.ckpt")
        if not ckpt_path.is_file():
            print(f"{run}: no checkpoint, skipping", flush=True)
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        results[run] = {}
        for family, dm in datamodules.items():
            rel_l2, n = eval_rel_l2(model, dm, DEVICE)
            results[run][family] = rel_l2
            print(f"{run:>24}  {family:>7}  rel_l2 = {rel_l2:.5f}  (n={n})", flush=True)

    print(f"\n{'run':>24}  " + "  ".join(f"{f:>9}" for f in FAMILIES))
    for run, per_family in results.items():
        print(f"{run:>24}  " + "  ".join(f"{per_family[f]:9.5f}" for f in FAMILIES))

    with open("rel_l2_3d_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved rel_l2_3d_results.json")
