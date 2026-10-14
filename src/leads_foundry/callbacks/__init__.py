import matplotlib.pyplot as plt
from lightning.pytorch.callbacks import Callback
import torch
from torch import nn

import numpy as np
import PIL

from typing import Callable,Union,List

import functools

from lightning.pytorch.utilities import rank_zero_deprecation
import time 

class Load(Callback):
    def __init__(self, module, path):
        super().__init__()
        self.module = module
        self.path = path

    def on_fit_start(self, trainer, pl_module):
        checkpoint = torch.load(self.path)
        state_dict = {
            k.split(self.module+".")[1]: v
            for k, v in checkpoint["state_dict"].items()
            if k.startswith(self.module+".")
        }
        getattr(pl_module,self.module).load_state_dict(state_dict)

class LoadBackbone(Callback):
    def __init__(self, path, strict: bool = True, reset_global_step: bool = False):
        super().__init__()
        self.path = path
        self.strict = strict
        self.reset_global_step = reset_global_step

    def on_fit_start(self, trainer, pl_module):
        rank_zero_deprecation('LoadBackbone Callback will be deprecated. Switch to Load')
        checkpoint = torch.load(self.path, map_location="cpu")
        state_dict = {
            k.split("backbone.")[1]: v
            for k, v in checkpoint["state_dict"].items()
            if k.startswith("backbone.")
        }
        pl_module.backbone.load_state_dict(state_dict, strict=self.strict)

class LoadModel(Callback):
    """Load FULL model weights (tokenizer + backbone + taskheads) from a checkpoint."""

    def __init__(self, path, strict: bool = True, reset_global_step: bool = False):
        super().__init__()
        self.path = path
        self.strict = strict
        self.reset_global_step = reset_global_step

    def on_fit_start(self, trainer, pl_module):
        print("Loading old weights")
        checkpoint = torch.load(self.path, map_location="cpu")
        pl_module.load_state_dict(checkpoint["state_dict"], strict=self.strict)
        print("Success loading old weights!")


class FreezeBackbone(Callback):
    def __init__(self):
        super().__init__()

    def on_fit_start(self, trainer, pl_module):
        pl_module.backbone.freeze()



class Freeze(Callback):
    def __init__(self,module):
        super().__init__()
        self.module = module

    def on_fit_start(self, trainer, pl_module):
        module_ = getattr(pl_module,self.module)

        for param in module_.parameters():
            param.requires_grad = False


class Plot(Callback):
    def __init__(self, plotter: Callable):
        self.plotter = plotter
        self.name = plotter.__name__

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            epoch = trainer.current_epoch
            fig = self.plotter(trainer, pl_module)
            fig.canvas.draw()
            b = fig.canvas.tostring_argb()
            w_h = fig.canvas.get_width_height()
            b = np.array(bytearray(b)).reshape(*w_h, 4)
            b = b[..., [1, 2, 3, 0]].tobytes()
            img = PIL.Image.frombytes("RGBA", w_h, b)
            #__import__('ipdb').set_trace()
            for logger in trainer.loggers:
                if hasattr(logger, "experiment") and hasattr(
                    logger.experiment, "log_image"
                ):
                    logger.experiment.log_image(
                        logger.run_id,
                        img,
                        self.name + f"_epoch_{epoch:04d}.png",
                    )
            plt.close(fig)


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.W_a = nn.Parameter(torch.randn(in_dim, rank) * std_dev)
        self.W_b = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x):
        x = self.alpha * (x @ self.W_a @ self.W_b)
        return x


import pdb
class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        ).to(self.linear.weight.device)
        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x):
        with torch.no_grad():
            lx = self.linear(x)
        return lx + self.lora(x)


class LoRa(Callback):
    def __init__(self,module:Union[str,List[str]],
                 rank):
        super().__init__()
        alpha = 1./rank
        toLoRa = functools.partial(LinearWithLoRA,rank=rank,alpha=alpha)
        if isinstance(module,list):
            moduleNames = module
        else:
            moduleNames = [module]

        def toLoRaTree_(module):
            if isinstance(module,torch.nn.modules.linear.Linear):
                return toLoRa(module)
            else:
                for k,c in module.named_children():
                    lora_c = toLoRaTree_(c)
                    module.set_submodule(k,lora_c)
                    #setattr(module,k,lora_c)
                    #module.qkv = lora_c
                return module
        self.toLoRaTree_ = toLoRaTree_

        def LoRafy(module):
            for param in module.parameters():
                param.requires_grad = False
            return toLoRaTree_(module)

        def toLoRaTree(module):
            [module.set_submodule(k,LoRafy(c)) if k in moduleNames
                                else module.set_submodule(k,toLoRaTree(c))
                                                for k,c in module.named_children()]
            return module

        self.toLoRaTree = toLoRaTree


    def on_fit_start(self, trainer, pl_module):
        self.toLoRaTree(pl_module)
        #setattr(pl_module,"backbone",self.toLoRaTree_(pl_module.backbone))
        trainer.optimizers = [pl_module.configure_optimizers()]
