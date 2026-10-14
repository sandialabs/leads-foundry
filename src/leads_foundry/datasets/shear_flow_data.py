"""
LightningDataModule for The Well ``shear_flow`` dataset (temporal / video PDE data).

Each HDF5 file holds one (Reynolds, Schmidt) pair with 32 trajectories x 200
timesteps on a 256x512 grid and three physical fields:

    t0_fields/pressure  (32, 200, 256, 512)
    t0_fields/tracer    (32, 200, 256, 512)
    t1_fields/velocity  (32, 200, 256, 512, 2)   # [vx, vy]

We expose these as a 4-channel field stacked in the order
``[pressure, tracer, vx, vy]`` (matching ``stats.yaml`` which is given by the dataset).

Two sampling modes:
    - ``"clip"``: returns ``{"clip": (C, T, H, W)}`` for VideoMAE pretraining.
    - ``"ar"``:   returns ``{"context": (C, k, H, W), "target": (C, H, W)}`` for
                  single-next-frame autoregressive finetuning.

Eventually, this should be subbed out by the Vistaloader, and this is currently a
bandaid solution; it is not optimized in anyway whatsoever.

Each sample carries its file's ``(Reynolds, Schmidt)`` pair (read from the HDF5
attrs). These are ignored during VideoMAE pretraining and used as a conditioning
token during autoregressive finetuning (see ``tasks/video_ar.py``).

Sampling is stochastic (a random file/trajectory/time-window per ``__getitem__``),
following the pattern in ``datasets/burgers_data_ar.py``.  HDF5 handles are opened
"on-demand" inside the worker process because h5py file handles are not fork-safe.
"""

import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch import LightningDataModule


# Channel order used throughout (matches stats.yaml ordering).
FIELD_CHANNELS = ["pressure", "tracer", "vx", "vy"]
NUM_CHANNELS = len(FIELD_CHANNELS)


class _ShearFlowBase(Dataset):
    """Shared HDF5 indexing / lazy-handle logic for shear_flow datasets."""

    def __init__(
        self,
        files: List[str],
        window: int,
        num_samples_per_epoch: int,
    ):
        """
        Args:
            files: Paths to HDF5 files, one per (Reynolds, Schmidt) pair.
            window: Number of consecutive frames read per sample.
            num_samples_per_epoch: Virtual dataset length; controls epoch size
                independently of the real data cardinality.

        Raises:
            ValueError: If files is empty or window exceeds available timesteps.
        """
        if len(files) == 0:
            raise ValueError("No HDF5 files provided to ShearFlow dataset")
        self.files = files
        self.window = window
        self.num_samples_per_epoch = num_samples_per_epoch

        # None here so each worker initializes its own handle dict after forking.
        self._handles: Optional[Dict[str, "h5py.File"]] = None  # noqa: F821

        # Open-and-close in the main process (before fork) to read shape metadata
        # and per-file (Reynolds, Schmidt) parameters.
        with h5py.File(self.files[0], "r") as f:
            shape = f["t0_fields/tracer"].shape  # (n_traj, n_steps, H, W)
        self.n_traj = shape[0]
        self.n_steps = shape[1]
        self.height = shape[2]
        self.width = shape[3]

        if self.n_steps < self.window:
            raise ValueError(
                f"window={self.window} exceeds available timesteps={self.n_steps}"
            )

        self.params: List[Tuple[float, float]] = []
        for path in self.files:
            with h5py.File(path, "r") as f:
                self.params.append(
                    (float(f.attrs["Reynolds"]), float(f.attrs["Schmidt"]))
                )

    def _handle(self, path: str):
        """Return a cached h5py file handle, opening it on first access.

        Handles are created inside the worker process (after fork) so each
        worker owns an independent file descriptor.

        Args:
            path: Absolute path to an HDF5 file.

        Returns:
            An open ``h5py.File`` in read mode.
        """
        if self._handles is None:
            self._handles = {}
        if path not in self._handles:
            self._handles[path] = h5py.File(path, "r")
        return self._handles[path]

    def _read_window(self, file_idx: int, traj: int, t0: int, length: int) -> Tensor:
        """Read ``length`` consecutive frames from a specific file.

        Args:
            file_idx: Index into ``self.files`` (and ``self.params``).
            traj: Trajectory index within the file.
            t0: Start timestep.
            length: Number of frames to read.

        Returns:
            Float32 tensor of shape ``(C, length, H, W)``, channels-first.
        """
        path = self.files[file_idx]
        f = self._handle(path)
        t1 = t0 + length

        pressure = f["t0_fields/pressure"][traj, t0:t1]  # (L, H, W)
        tracer = f["t0_fields/tracer"][traj, t0:t1]  # (L, H, W)
        velocity = f["t1_fields/velocity"][traj, t0:t1]  # (L, H, W, 2)

        stacked = np.stack(
            [pressure, tracer, velocity[..., 0], velocity[..., 1]], axis=0
        )  # (C, L, H, W); np.stack always returns contiguous memory

        return torch.from_numpy(stacked).float()

    def __len__(self) -> int:
        """Return the virtual epoch length"""
        return self.num_samples_per_epoch

    def _sample_indices(self, length: int):
        """Draw a random (file, trajectory, start-time) triple.

        Args:
            length: Window length; constrains the valid range of t0.

        Returns:
            Tuple of ``(file_idx, traj, t0)``.
        """
        file_idx = int(torch.randint(0, len(self.files), (1,)).item())
        traj = int(torch.randint(0, self.n_traj, (1,)).item())
        t0 = int(torch.randint(0, self.n_steps - length + 1, (1,)).item())
        return file_idx, traj, t0


class ShearFlowClipDataset(_ShearFlowBase):
    """Returns ``{"clip": (C, T, H, W)}`` clips for VideoMAE pretraining."""

    def __init__(
        self,
        files: List[str],
        clip_len: int = 8,
        num_samples_per_epoch: int = 10000,
    ):
        """Args:
        files: HDF5 file paths.
        clip_len: Number of frames per clip (= T in the returned tensor).
        num_samples_per_epoch: Virtual epoch length.
        """
        super().__init__(files, clip_len, num_samples_per_epoch)
        self.clip_len = clip_len

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        """Return a randomly sampled clip; ``idx`` is ignored.

        Returns:
            Dict with keys ``"clip"`` (C, T, H, W), ``"reynolds"``, ``"schmidt"``.
        """
        file_idx, traj, t0 = self._sample_indices(self.clip_len)
        clip = self._read_window(file_idx, traj, t0, self.clip_len)  # (C, T, H, W)
        re, sc = self.params[file_idx]
        return {
            "clip": clip,
            "reynolds": torch.tensor(re, dtype=torch.float32),
            "schmidt": torch.tensor(sc, dtype=torch.float32),
        }


class ShearFlowARDataset(_ShearFlowBase):
    """Returns ``{"context": (C, k, H, W), "target": (C, H, W)}`` for AR finetuning.

    where k is context_len
    """

    def __init__(
        self,
        files: List[str],
        context_len: int = 8,
        num_samples_per_epoch: int = 10000,
    ):
        """Args:
        files: HDF5 file paths.
        context_len: Number of context frames k; the target is frame k+1.
        num_samples_per_epoch: Virtual epoch length.
        """
        # Read k+1 frames in one contiguous HDF5 slice, then split.
        super().__init__(files, context_len + 1, num_samples_per_epoch)
        self.context_len = context_len

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        """Return a randomly sampled context/target pair; ``idx`` is ignored.

        Returns:
            Dict with keys:
                ``"context"``:  shape ``(C, k, H, W)``
                ``"target"``:   shape ``(C, H, W)`` — the frame immediately after context.
                ``"reynolds"``: scalar float32
                ``"schmidt"``:  scalar float32
        """
        file_idx, traj, t0 = self._sample_indices(self.context_len + 1)
        window = self._read_window(
            file_idx, traj, t0, self.context_len + 1
        )  # (C, k+1, H, W)
        context = window[:, : self.context_len]  # (C, k, H, W)
        target = window[:, self.context_len]  # (C, H, W) — time dim dropped
        re, sc = self.params[file_idx]
        return {
            "context": context,
            "target": target,
            "reynolds": torch.tensor(re, dtype=torch.float32),
            "schmidt": torch.tensor(sc, dtype=torch.float32),
        }


class ShearFlowDataModule(LightningDataModule):
    """LightningDataModule for shear_flow VideoMAE / autoregressive training.

    Args:
        data_dir: Root of the shear_flow dataset (expects ``data/train`` and
            ``data/valid`` subdirectories of ``*.hdf5`` files).
        mode: ``"clip"`` (VideoMAE pretrain) or ``"ar"`` (autoregressive finetune).
        batch_size: Batch size for all dataloaders.
        clip_len: Frames per clip in ``"clip"`` mode.
        context_len: Context frames in ``"ar"`` mode (target is the next frame).
        num_train_samples: Virtual train epoch length.
        num_val_samples: Virtual val epoch length.
        num_workers: DataLoader worker processes.
        pin_memory: Pin host memory for faster GPU transfer.
        seed: Base RNG seed; each worker gets ``seed + worker_id``.
    """

    def __init__(
        self,
        data_dir: str,
        mode: str = "clip",
        batch_size: int = 4,
        clip_len: int = 8,
        context_len: int = 8,
        num_train_samples: int = 10000,
        num_val_samples: int = 1000,
        num_workers: int = 4,
        pin_memory: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        if mode not in ("clip", "ar"):
            raise ValueError(f"mode must be 'clip' or 'ar', got {mode!r}")
        self.save_hyperparameters()

        self.data_dir = data_dir
        self.mode = mode
        self.batch_size = batch_size
        self.clip_len = clip_len
        self.context_len = context_len
        self.num_train_samples = num_train_samples
        self.num_val_samples = num_val_samples
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.seed = seed

        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None

    def _files(self, split: str) -> List[str]:
        """Glob HDF5 files for a given split, supporting two directory layouts.

        Args:
            split: ``"train"`` or ``"valid"``.

        Returns:
            Sorted list of absolute HDF5 file paths.

        Raises:
            FileNotFoundError: If no ``.hdf5`` files are found under either layout.
        """
        for sub in (Path(self.data_dir) / "data" / split, Path(self.data_dir) / split):
            files = sorted(glob.glob(str(sub / "*.hdf5")))
            if files:
                return files
        raise FileNotFoundError(
            f"No .hdf5 files found for split '{split}' under {self.data_dir}"
        )

    def _make_dataset(self, files: List[str], num_samples: int) -> Dataset:
        """Instantiate the correct dataset class for the configured mode.

        Args:
            files: HDF5 file paths for this split.
            num_samples: Virtual epoch length.

        Returns:
            A ``ShearFlowClipDataset`` or ``ShearFlowARDataset``.
        """
        if self.mode == "clip":
            return ShearFlowClipDataset(
                files, clip_len=self.clip_len, num_samples_per_epoch=num_samples
            )
        return ShearFlowARDataset(
            files,
            context_len=self.context_len,
            num_samples_per_epoch=num_samples,
        )

    def _worker_init_fn(self, worker_id: int):
        """Seed each worker's RNG independently so they sample different windows.

        Args:
            worker_id: Index assigned by PyTorch DataLoader (0 to num_workers-1).
        """
        seed = self.seed + worker_id
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))

    def setup(self, stage: Optional[str] = None):
        """Build train and val datasets.

        Args:
            stage: Lightning stage string; datasets are built only for ``"fit"``.
        """
        if stage in ("fit", None):
            self.train_dataset = self._make_dataset(
                self._files("train"), self.num_train_samples
            )
            self.val_dataset = self._make_dataset(
                self._files("valid"), self.num_val_samples
            )

    def train_dataloader(self) -> DataLoader:
        """Return the training DataLoader.

        Returns:
            DataLoader with shuffle, drop_last, and persistent workers enabled.
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True,  # keeps batch sizes uniform for DDP
            persistent_workers=self.num_workers > 0,  # avoids re-forking each epoch
            worker_init_fn=self._worker_init_fn,
        )

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader.

        Returns:
            DataLoader without shuffle; otherwise identical settings to train.
        """
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True,
            persistent_workers=self.num_workers > 0,
            worker_init_fn=self._worker_init_fn,
        )
