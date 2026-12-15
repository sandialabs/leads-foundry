"""
On-the-fly u0 samples: 0.05 + 0.2 * (band-limited periodic Gaussian field),
the Python port of  randnfun2(lam, dom, 'trig') based on
data/swift_hohenberg 's matlab file

Generation here is cheap numpy (one 128^2 ifft2, ~100 us), so fields are built
directly in ``__getitem__`` on CPU workers.
Each sample is a pure function of (seed, split_id, idx), so runs are reproducible
and DDP ranks stay disjoint under the automatic DistributedSampler.

Again, the key is that everything is characterized by the seed, so need to be careful.
Should eventually double check a bit.
"""

from typing import Dict, Tuple

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset


class RandnFieldDataset(Dataset):
    """Yields ``{"u0": (1, N, N)}`` float32 tensors, N = n+1 if closed else n."""

    def __init__(
        self,
        n: int = 128,
        lam: float = 5.0,
        dom: Tuple[float, float, float, float] = (0, 128, 0, 128),
        closed: bool = False,
        num_samples: int = 100,
        seed: int = 0,
        split_id: int = 0,
    ):
        """
        n, lam, dom are all artifacts of the ported matlab file
        closed is also a matlab artifact of wrapping around so 128 -> 129 with the last row being
        useless.
        """
        ax, bx, ay, by = dom
        Lx, Ly = bx - ax, by - ay
        if n <= 2 * max(Lx, Ly) / lam:
            raise ValueError(
                f"n={n} underresolves lam={lam}; need n > {2 * max(Lx, Ly) / lam:.0f}"
            )

        self.n, self.closed = n, closed
        self.num_samples, self.seed, self.split_id = num_samples, seed, split_id

        # Stuff for random field; double checked against gen_ic.py in the data generation
        k = np.fft.fftfreq(n, d=1.0 / n)
        KX, KY = np.meshgrid(k, k, indexing="ij")
        self._mask = (lam * KX / Lx) ** 2 + (lam * KY / Ly) ** 2 <= 1.0
        self._scale = n**2 / np.sqrt(self._mask.sum())

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.split_id, idx])

        # Python ported initialization
        n = self.n
        c = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        f = np.real(np.fft.ifft2(c * self._mask)) * self._scale  # pointwise N(0,1)
        if self.closed:
            f = np.pad(f, (0, 1), mode="wrap")  # (n+1, n+1), f(L)=f(0)

        u0 = 0.05 + 0.2 * f
        u0 = torch.from_numpy(u0).float().unsqueeze(0)
        return {"forcing": u0, "solution": u0.clone()}


class RandnFieldDataModule(LightningDataModule):
    """Reproducible train/val/test streams of u0 fields, nothing on disk."""

    def __init__(
        self,
        n: int = 128,
        lam: float = 5.0,
        dom: Tuple[float, float, float, float] = (0, 128, 0, 128),
        closed: bool = False,
        batch_size: int = 32,
        num_train_samples: int = 100_000,
        num_val_samples: int = 20_000,  # Like others, we use 20000 for ostensible 80/20 split
        num_workers: int = 8,
        seed: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage: str = "") -> None:
        hp = self.hparams
        common = dict(n=hp.n, lam=hp.lam, dom=hp.dom, closed=hp.closed, seed=hp.seed)
        # split_ids 0/1/2 keep the coefficient streams disjoint.
        self.train_set = RandnFieldDataset(
            num_samples=hp.num_train_samples, split_id=0, **common
        )
        self.val_set = RandnFieldDataset(
            num_samples=hp.num_val_samples, split_id=1, **common
        )
        self.test_set = RandnFieldDataset(
            num_samples=hp.num_val_samples, split_id=2, **common
        )

    def _loader(self, ds: Dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            drop_last=drop_last,
            pin_memory=True,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False, drop_last=False)


if __name__ == "__main__":
    dm = RandnFieldDataModule(num_train_samples=100, batch_size=100, num_workers=0)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))["u0"]
    print(
        f"batch {tuple(batch.shape)}   mean={batch.mean():.4f} (target 0.05)   "
        f"std={batch.std():.4f} (target 0.20)"
    )
