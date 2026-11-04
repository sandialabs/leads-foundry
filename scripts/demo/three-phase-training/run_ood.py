import argparse
from pathlib import Path

import torch
from lightning import Trainer
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger

from leads_foundry.backbones.vit import ViTBackbone
from leads_foundry.callbacks.plot_callbacks import BasicPlotCallback
from leads_foundry.datasets.allen_cahn_data import ACDataModule
from leads_foundry.tasks.cnn_segmentation import CNNSegmentationHead
from leads_foundry.tasks.mae_model import ACFinetune
from leads_foundry.utils.normalizer import IQRWithRolloff, NormalizerPreprocess

parser = argparse.ArgumentParser()
parser.add_argument("DATASET_DIR")
args = parser.parse_args()

RUN_SUFFIX = "_cnn_decoder"

# Matches allen_cahn_finetune.yaml, which now mirrors the latest ablation recipe.
model = ACFinetune(
    preprocess_first=True,
    preprocess=NormalizerPreprocess(IQRWithRolloff()),
    taskhead=CNNSegmentationHead(
        num_features=768,
        loss_type="rel_l2",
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
        return_nlc=False,
    ),
)


def load_and_test(ckpt_path, run_name, data):
    file_path = Path(ckpt_path)
    if not file_path.is_file():
        return

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])

    mlflow_logger = MLFlowLogger(
        tracking_uri="./mlruns",
        experiment_name="test_ood",
        run_name=run_name,
    )
    csv_logger = CSVLogger(
        save_dir="./logs",
        name="test_ood",
        version=run_name,
    )

    trainer = Trainer(
        accelerator="gpu",
        devices=[7],
        logger=[mlflow_logger, csv_logger],
        callbacks=[BasicPlotCallback()],
    )

    # A bit of a hack; no need to write the test loader
    trainer.validate(model, dataloaders=data.test_dataloader())


def run_finetuning(shards, pretrained_shards, seed, ood_type, data):
    run_name = (
        f"finetune_{shards}_pretrained_{pretrained_shards}_seed{seed}{RUN_SUFFIX}"
    )
    ckpt_path = f"logs/steady_state/{run_name}/checkpoints/last.ckpt"
    load_and_test(ckpt_path, f"{run_name}_ood{ood_type}", data)


if __name__ == "__main__":
    ood_type = "poly"
    data = ACDataModule(
        dataset_dir=args.DATASET_DIR,
        batch_size=128,
        max_shards=-1,
    )

    for pretrained in [10]:
        for shards in [10]:
            for seed in [42]:
                print(f"\n{'=' * 50}")
                print(
                    f"Testing OOD on {shards} with pretrained max_shards={pretrained} with seed={seed}"
                )
                print(f"{'=' * 50}\n")
                run_finetuning(
                    shards,
                    pretrained_shards=pretrained,
                    seed=seed,
                    ood_type=ood_type,
                    data=data,
                )
