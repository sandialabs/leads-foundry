import h5py
import matplotlib.tri as mtri

import torch
from torch.utils.data import Dataset, DataLoader, random_split

import lightning as L

from torch_geometric.transforms import FaceToEdge


class Face:
    def __init__(self, face):
        self.face = face
        self.num_nodes = face.max()


class PoissonData(Dataset):
    def __init__(self, f_str, n_samps):
        f = h5py.File(fstr, "r")

        self.data = f["data"][0:n_samps]
        self.y = f["points"][()]
        self.faces = f["faces"][()]

        self.tri = mtri.Triangulation(*self.y.T, self.faces)

        self.edge_index = FaceToEdge()(Face(torch.Tensor(self.faces.T))).edge_index.to(
            torch.int32
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return (
            self.data[idx, 0].astype("float32"),
            50.0 * self.data[idx, 1].astype("float32"),
        )


class Poisson_DataMod(L.LightningDataModule):
    def __init__(self, batch_size: int = 10, n_samps: int = None):
        super().__init__()
        self.batch_size = batch_size
        self.n_samps = n_samps

    def setup(self, stage: str = ""):
        self.data = PoissonData(n_samps=self.n_samps)

        N = len(self.data)
        N_train = int(0.6 * N)
        N_val = int(0.2 * N)
        N_test = N - N_train - N_val

        self.train_set, self.val_set, self.test_set = random_split(
            self.data,
            [N_train, N_val, N_test],
            generator=torch.Generator().manual_seed(42),
        )

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_set, batch_size=self.batch_size)
