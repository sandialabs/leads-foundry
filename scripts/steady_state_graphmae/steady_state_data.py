"""WebDataset loader for the steady-state -Delta u + u^3 = f data.

Copy of leads_foundry.datasets.allen_cahn_data.ACDataModule from the temporal
branch (the hyper_elasticity branch version still emits a synthetic `bc`
channel and has no `max_train_samples`), so this experiment does not depend on
which branch is checked out.
"""

import glob
import warnings
from typing import Optional

import torch
import webdataset as wds
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader


def decode_sample(sample):
    forcing = torch.from_numpy(sample["f.npy"]).unsqueeze(0)
    solution = torch.from_numpy(sample["u.npy"]).unsqueeze(0)
    return {"forcing": forcing.float(), "solution": solution.float()}


def custom_collate(batch):
    forcing = torch.stack([item["forcing"] for item in batch])
    solution = torch.stack([item["solution"] for item in batch])
    return {"forcing": forcing, "solution": solution}


class SteadyStateDataModule(LightningDataModule):
    """Yields {"forcing": (B, 1, H, W), "solution": (B, 1, H, W)}.

    Expects `{dataset_dir}/{train,val,test}/shard-*.tar` (1000 samples/shard).
    """

    def __init__(
        self,
        dataset_dir: str = "/data/steady_state_wds",
        batch_size: int = 16,
        num_workers: int = 8,
        shuffle_buf: int = 10000,
        max_shards: Optional[int] = -1,
        max_train_samples: Optional[int] = None,  # If we want less than each shard
        drop_last: Optional[bool] = None,
        epoch_samples: Optional[int] = 1000,  # Only used with max_train_samples
        test_split: str = "test",  # steady_state_wds has no test/; use "val" in-distribution
    ):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.batch_size = batch_size
        self.shuffle_buf = shuffle_buf
        self.max_shards = None if max_shards == -1 else max_shards
        self.num_workers = num_workers
        self.max_train_samples = max_train_samples
        self.drop_last = True if drop_last is None else drop_last
        self.epoch_samples = epoch_samples
        self.test_split = test_split

        if self.max_train_samples is not None:
            assert self.max_train_samples < 1000, "use max_shards for >= 1000 samples"
            if self.batch_size > self.max_train_samples and self.drop_last:
                raise ValueError(
                    f"batch_size={self.batch_size} > max_train_samples={self.max_train_samples}; "
                    f"with drop_last={self.drop_last} this yields zero batches"
                )
            if self.max_shards is None or self.max_shards > 1:
                warnings.warn(
                    "max_train_samples < 1000 with multiple shards: slice is per-worker, "
                    "so you'll get max_train_samples * num_workers samples. Set max_shards=1.",
                    stacklevel=2,
                )

    def make_loader(self, split="train"):
        pattern = f"{self.dataset_dir}/{split}/shard-*.tar"
        urls = sorted(glob.glob(pattern))
        if len(urls) == 0:
            raise FileNotFoundError(f"No shards found at {pattern}")

        # Prototype on fewer training shards; always evaluate on the full split
        if self.max_shards is not None and split == "train":
            urls = urls[: self.max_shards]

        dataset = wds.WebDataset(
            urls,
            shardshuffle=0,
            nodesplitter=wds.shardlists.split_by_node,
            empty_check=False,
        )
        if split == "train" and self.max_train_samples is not None:
            dataset = dataset.slice(self.max_train_samples)  # fixed first-n subset

        dataset = (
            dataset.shuffle(self.shuffle_buf if split == "train" else 0)
            .decode()
            .map(decode_sample)
        )
        if split == "train" and self.max_train_samples is not None and self.epoch_samples:
            # Tiny subsets make an epoch 1-4 steps and the per-epoch loader
            # restart dominates; cycle the subset so an epoch is a shard long.
            dataset = dataset.with_epoch(self.epoch_samples)

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            collate_fn=custom_collate,
            num_workers=min(self.num_workers, len(urls)),
            drop_last=self.drop_last,
            pin_memory=True,
        )

    def train_dataloader(self):
        return self.make_loader("train")

    def val_dataloader(self):
        return self.make_loader("val")

    def test_dataloader(self):
        return self.make_loader(self.test_split)
