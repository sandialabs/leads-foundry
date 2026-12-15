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

_EXP1 = os.path.join(os.path.dirname(__file__), "../scripts/demo/ablation-studies")


# ---------------------------------------------------------------------------
# Fake data and Lightning dataset
#
# Mimics ACDataModule and the WDS in it; we cannot test the real data
# unless we also push a sample up to Gitlab, but those are usually huge
#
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
# CLI Helpers
#
# The issue with using CLI is that there's a lot of implicit computation/helpers
# under the rug. The following helps us
# Honestly though, I (Marshall), don't understand this part and is using
# AI to generate most of this test. But I believe it's based on
# https://github.com/Lightning-AI/pytorch-lightning/blob/2844e9e2461e9f48a9b18759a58bbdc2ac4b5284/tests/tests_pytorch/test_cli.py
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


def _make_tiny(cfg: dict) -> dict:
    """Shrink backbone and heads to minimal size for fast CPU smoke tests."""
    backbone = cfg["model"]["init_args"]["backbone"]["init_args"]
    backbone["embed_dim"] = 64
    backbone["depth"] = 2
    backbone["num_heads"] = 4

    # MAETask: taskhead is a list
    for head in (
        cfg["model"]["init_args"].get("taskhead", [])
        if isinstance(cfg["model"]["init_args"].get("taskhead"), list)
        else []
    ):
        args = head.get("init_args", {})
        if "embed_dim" in args:
            args["embed_dim"] = 64
        if "decoder_dim" in args:
            args["decoder_dim"] = 64

    # ACFinetune: taskhead is a single dict
    th = cfg["model"]["init_args"].get("taskhead")
    if isinstance(th, dict):
        args = th.get("init_args", {})
        if "num_features" in args:
            args["num_features"] = 64
        if "decoder_channels" in args:
            args["decoder_channels"] = [32, 16, 8]

    return cfg


def _smoke_trainer():
    return Trainer(
        fast_dev_run=True,  # This is the key; only does 1 batch and for debugging purposes
        accelerator="cpu",  # TODO: do our gitlab have GPUs on it? it's really slow
        logger=False,  # Don't do Mlflow and other logging
        enable_checkpointing=False,  # No need to save checkpoints
        callbacks=[],  # Does not check plotting
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_mae_pretrain_one_batch():
    cfg = _make_tiny(_load_yaml("steady_state.yaml"))
    model = _instantiate(cfg["model"])
    _attach_optimizers(model, cfg["optimizer"], cfg.get("lr_scheduler"))
    _smoke_trainer().fit(model, datamodule=FakeACDataModule())


def test_mae_finetune_one_batch():
    cfg = _make_tiny(_load_yaml("steady_state_finetune.yaml"))
    model = _instantiate(cfg["model"])
    _attach_optimizers(model, cfg["optimizer"], cfg.get("lr_scheduler"))
    _smoke_trainer().fit(model, datamodule=FakeACDataModule())


# ---------------------------------------------------------------------------
# Tuple batches (hyperelasticity)
#
# HElasticityData yields (field (1,H,W), displacement (2,H,W)) tuples with the
# default collate, so MAETask must be told where the input is (input_key: 0).
# Guards against MAETask being hard-wired to one batch structure again.
# ---------------------------------------------------------------------------

_HYPER = os.path.join(os.path.dirname(__file__), "../scripts/hyperelasticity")


class _FakeTupleDataset(Dataset):
    def __init__(self, n: int = 4, img_size: int = 128):
        self.items = [
            (torch.randn(1, img_size, img_size), torch.randn(2, img_size, img_size))
            for _ in range(n)
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class FakeTupleDataModule(LightningDataModule):
    def __init__(self, batch_size: int = 2, img_size: int = 128):
        super().__init__()
        self.batch_size = batch_size
        self.img_size = img_size

    def _loader(self):
        return DataLoader(
            _FakeTupleDataset(n=self.batch_size * 2, img_size=self.img_size),
            batch_size=self.batch_size,
        )

    def train_dataloader(self):
        return self._loader()

    def val_dataloader(self):
        return self._loader()


def test_mae_pretrain_tuple_batches_one_batch():
    with open(os.path.join(_HYPER, "mae_pretrain.yaml")) as f:
        cfg = _make_tiny(yaml.safe_load(f))
    assert cfg["model"]["init_args"]["input_key"] == 0
    model = _instantiate(cfg["model"])
    _attach_optimizers(model, cfg["optimizer"], cfg.get("lr_scheduler"))
    _smoke_trainer().fit(model, datamodule=FakeTupleDataModule())
