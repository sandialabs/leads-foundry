"""
Autoregressive LightningDataModule for 1D time-dependent PDE data stored in PVD/VTU format.

The module samples consecutive time steps from random runs for autoregressive training.

MJ:
This code is generated; please do not use.
Only for testing purposes!!! And eventually only use PyVista!!!

TODO: batch should output dictionary?
"""

import glob
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch import LightningDataModule
import numpy as np

import meshio


def parse_pvd(pvd_path: str) -> List[Tuple[float, str]]:
    """
    Parse a PVD file and return a list of (timestep, vtu_path) tuples.

    PVD files are XML with structure:
    <VTKFile type="Collection">
      <Collection>
        <DataSet timestep="0.0" file="solution_000000.vtu"/>
        <DataSet timestep="0.1" file="solution_000001.vtu"/>
        ...
      </Collection>
    </VTKFile>
    """
    tree = ET.parse(pvd_path)
    root = tree.getroot()

    pvd_dir = Path(pvd_path).parent

    timesteps = []
    collection = root.find(".//Collection")
    if collection is None:
        raise ValueError(f"No Collection element found in {pvd_path}")

    for dataset in collection.findall("DataSet"):
        t = float(dataset.get("timestep", dataset.get("time", 0)))
        vtu_file = dataset.get("file")
        # VTU path is relative to PVD location
        vtu_path = str(pvd_dir / vtu_file)
        timesteps.append((t, vtu_path))

    # Sort by timestep (should already be sorted, but be safe)
    timesteps.sort(key=lambda x: x[0])
    return timesteps


def load_vtu_to_tensor(
    vtu_path: str, field_names: Optional[List[str]] = None
) -> Tensor:
    """
    Load a VTU file and convert to a torch Tensor.

    Args:
        vtu_path: Path to the VTU file
        field_names: List of point data field names to extract.
                     If None, extracts all point data fields.

    Returns:
        Tensor of shape (num_fields, num_points) or (num_points,) if single field
    """
    mesh = meshio.read(vtu_path)

    # Note that vtu points are always in 3D
    # points = np.array(mesh.points)[:, 0]
    # Points aren't really used?

    # Extract point data fields
    if field_names is None:
        field_names = list(mesh.point_data.keys())

    # Point data only for testing purposes
    arrays = [mesh.point_data[name] for name in field_names]

    # Stack all fields: (num_fields, num_points)
    # data = torch.tensor([arr.flatten() for arr in arrays], dtype=torch.float32)
    data = torch.from_numpy(np.stack([arr.flatten() for arr in arrays])).float()

    if data.shape[0] == 1:
        data = data.squeeze(0)  # (num_points,) for single field

    return data


class PDEAutoregressiveDataset(Dataset):
    """
    Dataset for autoregressive PDE training.

    For each sample, returns (u_t, u_{t+1}) where:
    - A run is randomly selected
    - A timestep t is randomly selected (excluding the last)
    - Returns the state at t and t+1
    """

    def __init__(
        self,
        data_dir: str,
        field_names: Optional[List[str]] = None,
        num_samples_per_epoch: int = 1000,
        cache_vtu: bool = True,
    ):
        """
        Args:
            data_dir: Directory containing PVD files and VTU files
            field_names: Which fields to extract from VTU files (None = all)
            num_samples_per_epoch: Number of samples to generate per epoch
            cache_vtu: Whether to cache loaded VTU data in memory
        """
        self.data_dir = Path(data_dir)
        self.field_names = field_names
        self.num_samples_per_epoch = num_samples_per_epoch
        self.cache_vtu = cache_vtu

        # Find all PVD files
        self.pvd_files = sorted(glob.glob(str(self.data_dir / "*.pvd")))
        if not self.pvd_files:
            raise ValueError(f"No PVD files found in {data_dir}")

        self.num_runs = len(self.pvd_files)

        # Parse each PVD to get timestep info
        self.run_data: List[List[Tuple[float, str]]] = []
        for pvd_path in self.pvd_files:
            timesteps = parse_pvd(pvd_path)
            if len(timesteps) < 2:
                raise ValueError(f"PVD file {pvd_path} has fewer than 2 timesteps")
            self.run_data.append(timesteps)

        # Cache for VTU data: {vtu_path: tensor}
        self._cache: Dict[str, Tensor] = {}

        # Store number of timesteps per run
        self.timesteps_per_run = [len(rd) for rd in self.run_data]

        print(f"Loaded {self.num_runs} runs from {data_dir}")
        print(f"Timesteps per run: {self.timesteps_per_run}")

    def _load_vtu(self, vtu_path: str) -> Tensor:
        """Load VTU with optional caching."""
        if self.cache_vtu and vtu_path in self._cache:
            return self._cache[vtu_path]

        data = load_vtu_to_tensor(vtu_path, self.field_names)

        if self.cache_vtu:
            self._cache[vtu_path] = data

        return data

    def __len__(self) -> int:
        return self.num_samples_per_epoch

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        """
        Returns a random (u_t, u_{t+1}) pair.

        Note: idx is ignored since we sample randomly. This is intentional for
        stochastic training where we want random samples each time.
        """
        # 1. Random run
        run_idx = torch.randint(0, self.num_runs, (1,)).item()
        run_timesteps = self.run_data[run_idx]
        num_timesteps = len(run_timesteps)

        # 2. Random timestep (excluding last)
        t_idx = torch.randint(0, num_timesteps - 1, (1,)).item()

        # 3. Get consecutive timesteps
        _, vtu_path_t = run_timesteps[t_idx]
        _, vtu_path_t1 = run_timesteps[t_idx + 1]

        # 4. Load VTU data
        u_t = self._load_vtu(vtu_path_t)
        u_t1 = self._load_vtu(vtu_path_t1)

        return u_t, u_t1

    def get_full_trajectory(self, run_idx: int) -> Tensor:
        """
        Load the full trajectory for a given run.

        Returns:
            Tensor of shape (num_timesteps, *field_shape)
        """
        run_timesteps = self.run_data[run_idx]
        trajectory = []
        for _, vtu_path in run_timesteps:
            trajectory.append(self._load_vtu(vtu_path))
        return torch.stack(trajectory, dim=0)


class PDEDataModule(LightningDataModule):
    """
    PyTorch Lightning DataModule for autoregressive PDE training.

    Usage:
        datamodule = PDEDataModule(
            data_dir="/path/to/pde_data",
            batch_size=32,
            field_names=["u"],  # or None for all fields
        )

        trainer = pl.Trainer(...)
        trainer.fit(model, datamodule)
    """

    def __init__(
        self,
        data_dir: str,
        batch_size: int = 32,
        field_names: Optional[List[str]] = None,
        num_train_samples: int = 10000,
        num_val_samples: int = 1000,
        num_test_samples: int = 1000,
        train_val_split: Tuple[float, float] = (0.8, 0.2),
        num_workers: int = 0,
        pin_memory: bool = True,
        cache_vtu: bool = True,
    ):
        """
        Args:
            data_dir: Directory containing PVD files
            batch_size: Batch size for dataloaders
            field_names: Which fields to extract (None = all)
            num_train_samples: Samples per training epoch
            num_val_samples: Samples per validation epoch
            num_test_samples: Samples for testing
            train_val_test_split: Fraction of runs for train/val/test
            num_workers: DataLoader workers (0 = main process)
            pin_memory: Pin memory for GPU transfer
            cache_vtu: Cache VTU data in memory
        """
        super().__init__()
        self.save_hyperparameters()

        self.data_dir = data_dir
        self.batch_size = batch_size
        self.field_names = field_names
        self.num_train_samples = num_train_samples
        self.num_val_samples = num_val_samples
        self.num_test_samples = num_test_samples
        self.train_val_split = train_val_split
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.cache_vtu = cache_vtu

        self.train_dataset: Optional[PDEAutoregressiveDataset] = None
        self.val_dataset: Optional[PDEAutoregressiveDataset] = None

    def setup(self, stage: Optional[str] = None):
        """
        Set up train/val/test datasets.

        Splits runs (not timesteps) into train/val/test to avoid data leakage.
        """
        # Get all PVD files
        pvd_files = sorted(glob.glob(str(Path(self.data_dir) / "*.pvd")))
        num_runs = len(pvd_files)

        # Split runs
        train_frac, _ = self.train_val_split
        n_train = int(num_runs * train_frac)

        train_pvds = pvd_files[:n_train]
        val_pvds = pvd_files[n_train:]

        print(
            f"Found {num_runs} runs; Splitting into {n_train=} and {num_runs - n_train=}"
        )

        if stage == "fit" or stage is None:
            self.train_dataset = PDEAutoregressiveDatasetFiltered(
                pvd_files=train_pvds,
                field_names=self.field_names,
                num_samples_per_epoch=self.num_train_samples,
                cache_vtu=self.cache_vtu,
            )
            self.val_dataset = PDEAutoregressiveDatasetFiltered(
                pvd_files=val_pvds,
                field_names=self.field_names,
                num_samples_per_epoch=self.num_val_samples,
                cache_vtu=self.cache_vtu,
            )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,  # Shuffling is somewhat redundant since sampling is random
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )


class PDEAutoregressiveDatasetFiltered(Dataset):
    """
    Same as PDEAutoregressiveDataset but takes explicit PVD file list.
    Used for train/val/test splitting by runs.
    """

    def __init__(
        self,
        pvd_files: List[str],
        field_names: Optional[List[str]] = None,
        num_samples_per_epoch: int = 10000,
        cache_vtu: bool = True,
    ):
        self.pvd_files = pvd_files
        self.field_names = field_names
        self.num_samples_per_epoch = num_samples_per_epoch
        self.cache_vtu = cache_vtu

        self.num_runs = len(self.pvd_files)
        if self.num_runs == 0:
            raise ValueError("No PVD files provided")

        # Parse each PVD
        self.run_data: List[List[Tuple[float, str]]] = []
        for pvd_path in self.pvd_files:
            timesteps = parse_pvd(pvd_path)
            if len(timesteps) < 2:
                raise ValueError(f"PVD file {pvd_path} has fewer than 2 timesteps")
            self.run_data.append(timesteps)

        self._cache: Dict[str, Tensor] = {}
        self.timesteps_per_run = [len(rd) for rd in self.run_data]

    def _load_vtu(self, vtu_path: str) -> Tensor:
        if self.cache_vtu and vtu_path in self._cache:
            return self._cache[vtu_path]

        data = load_vtu_to_tensor(vtu_path, self.field_names)

        if self.cache_vtu:
            self._cache[vtu_path] = data

        return data

    def __len__(self) -> int:
        return self.num_samples_per_epoch

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        run_idx = torch.randint(0, self.num_runs, (1,)).item()
        run_timesteps = self.run_data[run_idx]
        num_timesteps = len(run_timesteps)

        t_idx = torch.randint(0, num_timesteps - 1, (1,)).item()

        _, vtu_path_t = run_timesteps[t_idx]
        _, vtu_path_t1 = run_timesteps[t_idx + 1]

        u_t = self._load_vtu(vtu_path_t)
        u_t1 = self._load_vtu(vtu_path_t1)

        return u_t, u_t1

    def get_full_trajectory(self, run_idx: int) -> Tensor:
        run_timesteps = self.run_data[run_idx]
        trajectory = []
        for _, vtu_path in run_timesteps:
            trajectory.append(self._load_vtu(vtu_path))
        return torch.stack(trajectory, dim=0)
