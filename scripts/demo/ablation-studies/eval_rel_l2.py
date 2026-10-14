"""Compute dataset-level relative-L2 error over the full val set for each
completed finetune checkpoint (the logged val/rel_l2_error is a single
plotting sample and unusable). Mirrors run_test.py's model construction."""

import json

import torch
from leads_foundry.tasks.mae_model import ACFinetune
from leads_foundry.utils.normalizer import IQRWithRolloff, NormalizerPreprocess
from leads_foundry.tasks.cnn_segmentation import CNNSegmentationHead
from leads_foundry.backbones.vit import ViTBackbone
from leads_foundry.datasets.allen_cahn_data import ACDataModule
from pathlib import Path

RUNS = (
    [
        f"finetune_{ft}_pretrained_{pt}_seed42"
        for pt in [1, 10, 100]
        for ft in [1, 10, 100]
    ]
    + [f"finetune_nopretrained_{ft}_seed42" for ft in [1, 10, 100]]
    + [f"finetune_frozenbackbone_{ft}_pretrained_1_seed42" for ft in [1, 10]]
)

model = ACFinetune(
    preprocess_first=True,
    preprocess=NormalizerPreprocess(IQRWithRolloff()),
    taskhead=CNNSegmentationHead(
        num_features=768,
        loss_type="MSELoss",
        upsample_factor=8,
        decoder_channels=[256, 128, 64],
        residual=True,
        dropout=0.1,
    ),
    backbone=ViTBackbone(
        in_chans=1,
        img_size=128,
        patch_size=8,
        embed_dim=768,
        depth=12,
        num_heads=12,
        num_register_tokens=8,
    ),
)


@torch.no_grad()
def eval_rel_l2(model, loader, device):
    total, n = 0.0, 0
    for batch in loader:
        forcing = batch["forcing"].to(device)
        sol = batch["solution"].to(device)
        pred = model.forward(forcing)[0]
        diff = (pred - sol).flatten(1).norm(dim=1)
        denom = sol.flatten(1).norm(dim=1)
        total += (diff / denom).sum().item()
        n += sol.shape[0]
    return total / n, n


if __name__ == "__main__":
    device = "cuda:0"
    model = model.to(device).eval()

    data = ACDataModule(
        dataset_dir="data/steady-state/steady_state_wds",
        batch_size=128,
        max_shards=-1,
    )

    results = {}
    for run in RUNS:
        ckpt_path = Path(f"logs/steady_state/{run}/checkpoints/last.ckpt")
        if not ckpt_path.is_file():
            print(f"{run}: no checkpoint, skipping")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        rel_l2, n = eval_rel_l2(model, data.val_dataloader(), device)
        results[run] = rel_l2
        print(f"{run}: rel_l2 = {rel_l2:.5f}  (n={n})", flush=True)

    with open("rel_l2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved rel_l2_results.json")
