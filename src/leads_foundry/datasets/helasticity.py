import h5py
import matplotlib.tri as mtri
from joblib import Memory
import numpy as np
from functools import partial
import torch
from torch.utils.data import Dataset, DataLoader, random_split

import lightning as L


location = "./cachedir"
memory = Memory(location, verbose=0)



@memory.cache
def getdata(f_str):
    f = h5py.File(f_str)
    
    data = f['data'][()]
    faces = f['faces'][()]
    points = f['points'][()]
    
    triang = mtri.Triangulation(*points.T, faces)
    
    X = np.mgrid[-1:1:128j,-1:1:128j].transpose(1,2,0)
    
    def interpfield(d):
        interp = mtri.LinearTriInterpolator(triang, d)
        return interp(*X.T).data
    
    def interpall(d):
        return np.stack([np.apply_along_axis(interpfield,1,d) for d in np.unstack(d,axis=2)],axis=-1)
    
    gdata = interpall(data)
    return X, gdata, points, faces

@memory.cache
def getdataUS(f_str):
    f = h5py.File(f_str)
    
    data = f['data'][()]
    faces = f['faces'][()]
    points = f['points'][()]
    
    triang = mtri.Triangulation(*points.T, faces)
    
    return data, points, faces


class HElasticityData(Dataset):

    def __init__(self, f_str:str, n_samps=10000):
        self.f_str = f_str
        self.X, self.data, self.points, self.faces = getdata(f_str)
        self.data = np.nan_to_num(self.data.transpose((0,3,1,2)))
        self.data = self.data[0:n_samps]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return (
                self.data[idx,0:1].astype("float32"),
                self.data[idx,1:].astype("float32"),
        )

class HElasticityDataUS(HElasticityData):

    def __init__(self, f_str:str, n_samps=10000):
        self.f_str = f_str
        self.data, self.points, self.faces = getdataUS(f_str)
        self.data = self.data[0:n_samps]

    def __getitem__(self, idx):
        return (
                self.data[idx,:,0:1].astype("float32"),
                self.data[idx,:,1:].astype("float32"),
        )


class HElasticityDataMod(L.LightningDataModule):
    def __init__(self, f_str: str, batch_size: int = 10, n_samps: int = 10000, unstructured: bool = False):
        super().__init__()
        self.f_str = f_str
        self.batch_size = batch_size
        self.n_samps = n_samps
        self.unstructured = unstructured

    def setup(self, stage: str = ""):
        if self.unstructured:
            self.data = HElasticityDataUS(self.f_str, n_samps=self.n_samps)
        else:
            self.data = HElasticityData(self.f_str, n_samps=self.n_samps)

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

