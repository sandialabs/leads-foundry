from lightning.pytorch import LightningDataModule
import torch
import webdataset as wds
from torch.utils.data import DataLoader
import glob
from typing import Optional
import warnings


def decode_sample(sample):
    forcing = torch.from_numpy(sample["f.npy"]).unsqueeze(0)
    solution = torch.from_numpy(sample["u.npy"]).unsqueeze(0)

    # # Simulate having a boundary condition; Dirichlet for now
    # bc_channel = torch.zeros_like(solution)
    # assert solution.ndim == 3, "Why is this not three dimensional?"
    # bc_channel[0, 0, :] = solution[0, 0, :]
    # bc_channel[0, -1, :] = solution[0, -1, :]
    # bc_channel[0, :, 0] = solution[0, :, 0]
    # bc_channel[0, :, -1] = solution[0, :, -1]

    # return {"forcing": forcing.float(), "solution": solution.float(), "bc": bc_channel}
    return {"forcing": forcing.float(), "solution": solution.float()}


def custom_collate(batch):
    """
    Maybe unnecessary, but WDS gives a __key__
    """
    forcing = torch.stack([item["forcing"] for item in batch])
    solution = torch.stack([item["solution"] for item in batch])
    # bc = torch.stack([item["bc"] for item in batch])
    # return {"forcing": forcing, "solution": solution, "bc": bc}

    return {"forcing": forcing, "solution": solution}


class ACDataModule(LightningDataModule):
    def __init__(
        self,
        dataset_dir,
        batch_size: int = 32,
        num_workers: int = 16,
        shuffle_buf: int = 10000,
        max_shards: Optional[int] = -1,
        max_train_samples: Optional[int] = None,  # If we want less than each shard
        drop_last: Optional[bool] = None,
        epoch_samples: Optional[
            int
        ] = 1000,  # Only used with max_train_samples; see make_loader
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

        # There's some issues with using max_train_samples in the small limit
        if self.max_train_samples is not None:
            assert self.max_train_samples < 1000, ""
            if self.batch_size > self.max_train_samples and self.drop_last:
                raise ValueError(
                    f"batch_size={self.batch_size} > max_train_samples={self.max_train_samples}; "
                    "with drop_last={self.drop_last} this yields zero batches"
                )
            if self.max_train_samples < 1000 and (
                self.max_shards is None or self.max_shards > 1
            ):
                warnings.warn(
                    "max_train_samples < 1000 with multiple shards: slice is per-worker, "
                    "so you'll get max_train_samples * num_workers samples. Set max_shards=1.",
                    stacklevel=2,
                )

    def setup(self, stage=None):
        """
        WDS automatically does many things

        Except for train/test split; since the data is streaming we can't really split indices.
        """
        pass

    def make_loader(self, split="train"):
        # Expand shard patterns manually
        pattern = f"{self.dataset_dir}/{split}/shard-*.tar"

        # Grab all the files
        urls = sorted(glob.glob(pattern))
        if len(urls) == 0:
            raise FileNotFoundError(f"No shards found at {pattern}")

        # Can prototype on smaller datasets; still eval on full 20k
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
        if (
            split == "train"
            and self.max_train_samples is not None
            and self.epoch_samples
        ):
            # A tiny subset makes a Lightning epoch only 1-4 steps, and the per-epoch
            # dataloader restart (worker spawn + reopening the shard on NFS) then costs
            # more than the step itself (~0.45 s/epoch measured). Cycle through fresh
            # shuffled passes of the subset until an epoch holds `epoch_samples`
            # samples, so an epoch is as long as it is for a full shard.
            dataset = dataset.with_epoch(self.epoch_samples)

        # Note that this is an iterative-style dataset; shuffle is done with the WDS!
        num_workers = min(self.num_workers, len(urls))
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            collate_fn=custom_collate,
            num_workers=num_workers,
            drop_last=self.drop_last,
            pin_memory=True,
        )

    def train_dataloader(self):
        return self.make_loader("train")

    def val_dataloader(self):
        return self.make_loader("val")

    def test_dataloader(self):
        return self.make_loader("test")
