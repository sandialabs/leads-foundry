from lightning.pytorch import LightningDataModule
import torch
import webdataset as wds
from torch.utils.data import DataLoader
import glob
from typing import Optional


# Note that for Burgers with MAE training, the DataModule is the same as the AC
# The only difference is the collation, as there's no forcing function of correct dimensions;
def decode_sample(sample):
    solution = torch.from_numpy(sample["u.npy"]).unsqueeze(0)
    return {
        "forcing": solution.float(),
        "solution": solution.float(),
    }  # Solution in both forcing


def custom_collate(batch):
    """
    Maybe unnecessary, but WDS gives a __key__
    """
    forcing = torch.stack([item["forcing"] for item in batch])
    solution = torch.stack([item["solution"] for item in batch])
    return {"forcing": forcing, "solution": solution}


class BurgersDataModule(LightningDataModule):
    def __init__(
        self,
        dataset_dir,
        batch_size: int = 32,
        num_workers: int = 4,
        shuffle_buf: int = 10000,
        max_shards: Optional[int] = -1,
    ):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.batch_size = batch_size
        self.shuffle_buf = shuffle_buf
        self.max_shards = None if max_shards == -1 else max_shards
        self.num_workers = num_workers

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

        # Can prototype on smaller datasets
        if self.max_shards is not None:
            urls = urls[: self.max_shards]

        dataset = (
            wds.WebDataset(
                urls, shardshuffle=0, nodesplitter=wds.shardlists.split_by_node
            )  # No shuffle amongst shards
            .shuffle(self.shuffle_buf if split == "train" else 0)
            .decode()
            .map(decode_sample)
        )

        # Note that this is an iterative-style dataset; shuffle is done with the WDS!
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            collate_fn=custom_collate,
            num_workers=self.num_workers,
            drop_last=True,
        )

    def train_dataloader(self):
        return self.make_loader("train")

    def val_dataloader(self):
        return self.make_loader("val")
