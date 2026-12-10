import torch
from leads_foundry.tasks.mae_model import ACFinetune
from leads_foundry.utils.normalizer import IQRWithRolloff, NormalizerPreprocess
from leads_foundry.tasks.cnn_segmentation import CNNSegmentationHead
from leads_foundry.backbones.vit import ViTBackbone
from leads_foundry.datasets.allen_cahn_data import ACDataModule
from lightning import Trainer
from lightning.pytorch.loggers import MLFlowLogger, CSVLogger
from pathlib import Path
from leads_foundry.callbacks.plot_callbacks import BasicPlotCallback

import argparse

parser = argparse.ArgumentParser()

parser.add_argument("DATASET_DIR")

args = parser.parse_args()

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

if __name__ == "__main__":
    ood_type = "poly"  # radial or poly
    data = ACDataModule(
        dataset_dir=args.DATASET_DIR,
        batch_size=128,
        max_shards=-1,
    )

    for pretrained in [1, 10, 100]:
        for shards in [1, 10, 100]:
            for seed in [42]:
                print(f"\n{'=' * 50}")
                print(
                    f"Testing OOD on {shards} with pretrained max_shards={pretrained} with seed={seed}"
                )
                print(f"{'=' * 50}\n")

                ckpt_path = f"logs/allen_cahn/finetune_{shards}_pretrained_{pretrained}_seed{seed}/checkpoints/last.ckpt"

                file_path = Path(ckpt_path)
                if not file_path.is_file():
                    continue

                ckpt = torch.load(ckpt_path, map_location="cpu")

                model.load_state_dict(ckpt["state_dict"])

                mlflow_logger = MLFlowLogger(
                    tracking_uri="./mlruns",
                    experiment_name="test_ood",
                    run_name=f"finetune_{shards}_pretrained_{pretrained}_ood{ood_type}",
                )
                csv_logger = CSVLogger(
                    save_dir="./logs",
                    name="test_ood",
                    version=f"finetune_{shards}_pretrained_{pretrained}_ood{ood_type}",
                )

                trainer = Trainer(
                    accelerator="gpu",
                    devices=[7],
                    logger=[mlflow_logger, csv_logger],
                    callbacks=[BasicPlotCallback()],
                )

                # A bit of a hack; no need to write the test loader
                trainer.validate(model, dataloaders=data.test_dataloader())

    # For finetuned with no pretrained
    for shards in [1, 10, 100]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(f"Testing OOD on {shards} with no pretrain with seed={seed}")
            print(f"{'=' * 50}\n")

            ckpt_path = f"logs/allen_cahn/finetune_nopretrained_{shards}_seed{seed}/checkpoints/last.ckpt"

            file_path = Path(ckpt_path)
            if not file_path.is_file():
                continue

            ckpt = torch.load(ckpt_path, map_location="cpu")

            model.load_state_dict(ckpt["state_dict"])

            mlflow_logger = MLFlowLogger(
                tracking_uri="./mlruns",
                experiment_name="test_ood",
                run_name=f"finetune_{shards}_nopretrained_ood{ood_type}",
            )
            csv_logger = CSVLogger(
                save_dir="./logs",
                name="test_ood",
                version=f"finetune_{shards}_nopretrained_ood{ood_type}",
            )

            trainer = Trainer(
                accelerator="gpu",
                devices=[7],
                logger=[mlflow_logger, csv_logger],
                callbacks=[BasicPlotCallback()],
            )

            # A bit of a hack; no need to write the test loader
            trainer.validate(model, dataloaders=data.test_dataloader())

    # Test OOD for combined
    for shards in [1, 10, 100]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(f"Testing OOD on {shards} for combined")
            print(f"{'=' * 50}\n")

            ckpt_path = f"logs/combined_pretrain/finetune_{shards}_seed{seed}/checkpoints/last.ckpt"

            file_path = Path(ckpt_path)
            if not file_path.is_file():
                continue

            ckpt = torch.load(ckpt_path, map_location="cpu")

            model.load_state_dict(ckpt["state_dict"])

            mlflow_logger = MLFlowLogger(
                tracking_uri="./mlruns",
                experiment_name="test_ood",
                run_name=f"finetune_{shards}_seed{seed}_combined_ood{ood_type}",
            )
            csv_logger = CSVLogger(
                save_dir="./logs",
                name="test_ood",
                version=f"finetune_{shards}_seed{seed}_combined_ood{ood_type}",
            )

            trainer = Trainer(
                accelerator="gpu",
                devices=[0],
                logger=[mlflow_logger, csv_logger],
                callbacks=[BasicPlotCallback()],
            )

            # A bit of a hack; no need to write the test loader
            trainer.validate(model, dataloaders=data.test_dataloader())
