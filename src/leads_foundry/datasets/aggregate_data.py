from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader
from typing import Optional, List
import numpy as np


# See https://pytorch-lightning.readthedocs.io/en/1.0.8/multiple_loaders.html
# Unsure how would work in practice
# Below is what I hope to work...
class AggregateDataModule(LightningDataModule):
    def __init__(
        self,
        dms: List[LightningDataModule],
        sampling_probs: Optional[List[float]] = None,
        epoch_length: int = 1000,
        val_length: int = 1000,
    ):
        super().__init__()
        self.datamodules = dms

        # Uniform sampling if none is given; this shouuld be weighted differently!
        if sampling_probs is None:
            sampling_probs = [1.0 / self.num_loaders] * self.num_loaders
        self.sampling_probs = sampling_probs
        assert len(dms) == len(sampling_probs), (
            "Probability should be equal to the number"
        )
        self.epoch_length = epoch_length
        self.val_length = val_length

        assert len(dms) == len(sampling_probs), (
            "Probability should be equal to the number of data modules"
        )
        self.epoch_length = epoch_length
        self.val_length = val_length

    def setup(self, stage=None):
        for dm in self.datamodules:
            dm.setup(stage)

    def train_dataloader(self):
        # Get individual loaders
        loaders = [dm.train_dataloader() for dm in self.datamodules]
        return HeterogeneousBatchLoader(loaders, self.sampling_probs, self.epoch_length)

    def val_dataloader(self):
        # Get individual loaders
        loaders = [dm.val_dataloader() for dm in self.datamodules]
        return HeterogeneousBatchLoader(loaders, self.sampling_probs, self.val_length)


# Need to maintain some sort of DataLoader of Dataloader*s*
# Right now this is some stupid thing
class HeterogeneousBatchLoader:
    def __init__(
        self,
        dataloaders: List[DataLoader],
        sampling_probs: Optional[List[float]] = None,
        epoch_length: int = 1000,  # How many batches total per epoch
    ):
        self.dataloaders = dataloaders
        self.num_loaders = len(dataloaders)
        self._length = epoch_length
        self._steps = 0

        self.sampling_probs = np.array(sampling_probs)
        assert np.isclose(self.sampling_probs.sum(), 1.0), (
            "Sampling probs must sum to 1"
        )

        self.iterators: List = []

    def __iter__(self):
        self.iterators = [iter(loader) for loader in self.dataloaders]
        self._steps = 0
        return self

    def __next__(self):
        if self._steps >= self._length:
            raise StopIteration

        # Sample which dataset to use
        dataset_id = np.random.choice(self.num_loaders, p=self.sampling_probs)
        try:
            batch = next(self.iterators[dataset_id])
        except StopIteration:
            # Restart this iterator and try again
            self.iterators[dataset_id] = iter(self.dataloaders[dataset_id])
            batch = next(self.iterators[dataset_id])

        # Return batch with dataset identifier
        # Eventually; it'll have to be like this...
        # return {'batch': batch, 'dataset_id': dataset_id}

        self._steps += 1
        return batch

    def __len__(self):
        """
        Returns approximate length based on weighted average of dataloader lengths.
        This is somewhat arbitrary for heterogeneous sampling.
        """
        return self._length

        # This doesn't work for WDS datasets since we technically don't know length from streaming.
        # # print(f'--- Trying to approximate length ----{self._length}')
        # if self._length is None:
        #     # print(f'--- wtf should run 1----{self._length}')
        #     lengths = [len(loader) for loader in self.dataloaders]
        #     # print(f'--- wtf should run 2----{lengths=}')

        #     # Weighted average of lengths
        #     self._length = int(np.sum(np.array(lengths) * self.sampling_probs))
        #     # print(f'--- wtf should run 3----{self._length=}')
        # # print(f'{self._length} ... wtf?')
        # return self._length
