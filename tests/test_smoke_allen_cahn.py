"""Smoke tests for the allen_cahn exp1 training pipeline.

Each test runs a single batch of fake data with fast_dev_run=True to verify
that forward/backward passes complete without touching disk or requiring GPU.
"""

import os
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch import LightningDataModule, Trainer

from leads_foundry.datasets.allen_cahn_data import custom_collate

_EXP1 = os.path.join(os.path.dirname(__file__), "../scripts/demo/exp1")


# ---------------------------------------------------------------------------
# Fake data
# ---------------------------------------------------------------------------


class _FakeACDataset(Dataset):
    def __init__(self, n: int = 4, img_size: int = 128):
        self.items = [
            {
                "forcing": torch.randn(1, img_size, img_size),
                "solution": torch.randn(1, img_size, img_size),
            }
            for _ in range(n)
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class FakeACDataModule(LightningDataModule):
    def __init__(self, batch_size: int = 2, img_size: int = 128):
        super().__init__()
        self.batch_size = batch_size
        self.img_size = img_size

    def _loader(self):
        return DataLoader(
            _FakeACDataset(n=self.batch_size * 2, img_size=self.img_size),
            batch_size=self.batch_size,
            collate_fn=custom_collate,
        )

    def train_dataloader(self):
        return self._loader()

    def val_dataloader(self):
        return self._loader()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_yaml(filename: str) -> dict:
    with open(os.path.join(_EXP1, filename)) as f:
        return yaml.safe_load(f)


def _instantiate(cfg):
    """Recursively instantiate class_path/init_args dicts."""
    if isinstance(cfg, dict):
        if "class_path" in cfg:
            module_path, cls_name = cfg["class_path"].rsplit(".", 1)
            import importlib

            cls = getattr(importlib.import_module(module_path), cls_name)
            init_args = {
                k: _instantiate(v) for k, v in cfg.get("init_args", {}).items()
            }
            return cls(**init_args)
        return {k: _instantiate(v) for k, v in cfg.items()}
    elif isinstance(cfg, list):
        return [_instantiate(v) for v in cfg]
    return cfg


def _attach_optimizers(model, optimizer_cfg, scheduler_cfg=None):
    import types

    import importlib

    opt_module, opt_cls_name = optimizer_cfg["class_path"].rsplit(".", 1)
    opt_kwargs = optimizer_cfg.get("init_args", {})
    opt_cls = getattr(importlib.import_module(opt_module), opt_cls_name)

    sched_cls = sched_kwargs = None
    if scheduler_cfg:
        s_path = scheduler_cfg["class_path"]
        s_module, s_cls_name = s_path.rsplit(".", 1)
        sched_cls = getattr(importlib.import_module(s_module), s_cls_name)
        sched_kwargs = scheduler_cfg.get("init_args", {})

    def configure_optimizers(self):
        optimizer = opt_cls(self.parameters(), **opt_kwargs)
        if sched_cls is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": sched_cls(optimizer, **sched_kwargs),
                "interval": "step",
                "frequency": 1,
            },
        }

    model.configure_optimizers = types.MethodType(configure_optimizers, model)


def _smoke_trainer():
    return Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        callbacks=[],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_mae_pretrain_one_batch():
    cfg = _load_yaml("allen_cahn.yaml")
    model = _instantiate(cfg["model"])
    _attach_optimizers(model, cfg["optimizer"], cfg.get("lr_scheduler"))
    _smoke_trainer().fit(model, datamodule=FakeACDataModule())


def test_mae_finetune_one_batch():
    cfg = _load_yaml("allen_cahn_finetune.yaml")
    model = _instantiate(cfg["model"])
    _attach_optimizers(model, cfg["optimizer"], cfg.get("lr_scheduler"))
    _smoke_trainer().fit(model, datamodule=FakeACDataModule())
