import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from torchvision.ops import MLP

import lightning as L

from torchdiffeq import odeint as odeint

import optree

# Adopted from Anthony Gruber's symplectic neural network code


class ODEfunc_SPNN(nn.Module):
    def __init__(self, dim, lE, lS, nE, nS):
        super(ODEfunc_SPNN, self).__init__()
        self.dim = dim
        self.energy = MLP(dim, [lE for _ in range(nE)] + [1], activation_layer=nn.Tanh)
        self.entropy = MLP(dim, [lS for _ in range(nS)] + [1], activation_layer=nn.Tanh)
        self.D1 = dim
        self.D2 = dim
        friction_vector = nn.Parameter(
            torch.randn((self.D1, self.D2), requires_grad=True)
        )
        Poisson_matrix = nn.Parameter(
            torch.randn((self.D1, self.D1), requires_grad=True)
        )
        self.register_parameter("friction_vector", friction_vector)
        self.register_parameter("Poisson_matrix", Poisson_matrix)

    def reset_parameters(self):
        with torch.no_grad():
            self.friction_vector.set_(torch.randn(self.D1, self.D2))
            self.Poisson_matrix.set_(torch.randn(self.D1, self.D1))

    def Poisson_energy_matvec(self, y):
        L = (self.Poisson_matrix - torch.transpose(self.Poisson_matrix, 0, 1)) / 2.0
        return torch.einsum("ab,cb->ca", L, y)

    def friction_entropy_matvec(self, y):
        D = self.friction_vector @ torch.transpose(self.friction_vector, 0, 1)
        return torch.einsum("ab,cb->ca", D, y)

    def forward(self, t, y):
        E = self.energy(y)
        S = self.entropy(y)

        dE = torch.autograd.grad(E.sum(), y)[0]
        dS = torch.autograd.grad(S.sum(), y)[0]

        LdE = self.Poisson_energy_matvec(dE)
        MdS = self.friction_entropy_matvec(dS)
        output = LdE + MdS

        return output


def get_leaves(layer, leaves):
    if hasattr(layer, "reset_parameters"):
        leaves.append(layer)
    if hasattr(layer, "children"):
        for child in layer.children():
            get_leaves(child, leaves)


def get_resetter(module):
    leaves = []
    get_leaves(module, leaves)

    def resetter():
        [leaf.reset_parameters() for leaf in leaves]

    return resetter


class SPNN_DataSet(IterableDataset):
    def __init__(self, dim, lE, lS, nE, nS):
        super().__init__()

        self.dim = dim

        self.rhs = ODEfunc_SPNN(dim, lE, lS, nE, nS)
        ptree = {k: v.detach() for k, v in self.rhs.named_parameters()}

        p, self.unflatten = optree.integrations.torch.tree_ravel(ptree)
        self.pshape = p.shape

        self.resetter = get_resetter(self.rhs)

    # def evolve(self,p,t,y):
    #    return odeint(lambda t,y:torch.func.functional_call(self.rhs,self.unflatten(p),(t,y)),
    #                  y,t, rtol=1e-3, atol=1e-3, method='dopri5')
    #
    # def gen(self):
    #    x = torch.rand(self.dim)
    #    t = torch.cumsum(torch.rand(10)*.2+1e-4,0)
    #    p = torch.randn(self.pshape)
    #    u = torch.randn(1, self.dim)
    #    u.requires_grad=True
    #    v = self.evolve(p,t,u).detach().squeeze().T
    #    u.requires_grad=False
    #    return (p,x,t/100.,u[0]),v

    def gen(self):
        x = torch.rand(self.dim)
        t = torch.cumsum(torch.rand(10) + 1e-4, 0)
        u = torch.randn(1, self.dim)
        u.requires_grad = True
        self.resetter()
        v = (
            odeint(self.rhs, u, t, rtol=1e-3, atol=1e-3, method="dopri5")
            .detach()
            .squeeze()
            .T
        )
        u.requires_grad = False
        p = optree.integrations.torch.tree_ravel([*self.rhs.parameters()])[0].detach()
        return (p, x, t / 100.0, u[0]), v.T
        uu = torch.concat((p, x, t / 100.0, u[0]))
        return uu.detach(), v

    def __iter__(self):
        return (self.gen() for _ in __import__("itertools").count())


class SPNN_DataMod(L.LightningDataModule):
    def __init__(self, batch_size, num_workers):
        super().__init__()
        self.batch_size = batch_size
        self.data = SPNN_DataSet(4, 4, 4, 4, 4)
        self.num_workers = num_workers

    def train_dataloader(self):
        return DataLoader(
            self.data, batch_size=self.batch_size, num_workers=self.num_workers
        )
