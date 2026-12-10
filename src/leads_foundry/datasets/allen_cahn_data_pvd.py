from lightning.pytorch import LightningDataModule
import torch
from torch.utils.data import DataLoader
from typing import Optional

#from leads_atlas.datasets.pvd import PvdDataset
#from leads_atlas.transforms.sample_multiblock import SampleMultiBlock

from pathlib import Path


def custom_collate(batch):
    """
    Maybe unnecessary, but WDS gives a __key__
    """
    forcing = torch.stack([item["data"]["f"] for item in batch])
    solution = torch.stack([item["data"]["u"] for item in batch])

    # We need to permute this
    forcing = forcing.permute(0, 3, 1, 2)
    solution = solution.permute(0, 3, 1, 2)

    return {"forcing": forcing, "solution": solution}


class ACDataModule(LightningDataModule):
    def __init__(
        self,
        dataset_dir,
        pvd_name: str = "timeseries.pvd",
        batch_size: int = 32,
        num_workers: int = 4,
        shuffle_buf: int = 10000,
        max_shards: Optional[int] = -1,
    ):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.pvd_name = pvd_name
        self.batch_size = batch_size
        self.shuffle_buf = shuffle_buf
        self.max_shards = None if max_shards == -1 else max_shards
        self.num_workers = num_workers

    def setup(self, stage=None):
        """
        WDS automatically does many things

        Except for train/test split; since the data is streaming we can't really split indices.
        """
        print("Using PVD file shards")
        pass

    def make_loader(self, split="train"):
        ## Expand shard patterns manually
        # pattern = f"{self.dataset_dir}/{split}/shard-*.tar"

        # Grab all the files
        # urls = sorted(glob.glob(pattern))
        # if len(urls) == 0:
        #    raise FileNotFoundError(f"No shards found at {pattern}")

        # Can prototype on smaller datasets
        # if self.max_shards is not None:
        #    urls = urls[:self.max_shards]

        filepath = Path(self.dataset_dir) / self.pvd_name
        dataset = PvdDataset(
            filepath=filepath,
            transform=SampleMultiBlock(resolution=(128, 128)),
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
