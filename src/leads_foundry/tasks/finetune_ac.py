import torch

from typing import Union, Optional
import importlib

# Abstract classes to
from leads_foundry import TaskHead, Tokenizer, TaskPreprocess, Backbone
from leads_foundry.utils.mae import revin_normalize
from lightning import LightningModule


class RevINPreprocess(TaskPreprocess):
    """Per-instance normalization by mean and std (RevIN).

    Stores revin_mean and revin_std in kwargs so the training step
    can normalize the target with the same statistics.
    """

    def forward(self, x: torch.Tensor, **kwargs):
        x_norm, mean, std = revin_normalize(x)
        return x_norm, {**kwargs, "revin_mean": mean, "revin_std": std}


class ACFinetuneTask(LightningModule):
    def __init__(
        self,
        preprocess: TaskPreprocess,
        taskhead: TaskHead,
        backbone: Union[Backbone, str],
        tokenizer: Union[Tokenizer, str] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        prev_trainer: Optional[str] = None,
    ):
        """
        Simple finetuning task specifically for AC data.
        """
        super(ACFinetuneTask, self).__init__()

        components = [preprocess, taskhead, backbone, tokenizer]
        contains_string = any(isinstance(component, str) for component in components)
        if contains_string:
            assert prev_trainer is not None, "Loading weights require class"

            module_name, class_name = prev_trainer.rsplit(".", 1)
            cls = getattr(importlib.import_module(module_name), class_name)
            model = cls.load_from_checkpoint(backbone)

        self.preprocess = preprocess

        if isinstance(backbone, str):
            print("Loading from checkpoint")
            self.backbone = model.backbone
        else:
            print("Initializing new backbone")
            self.backbone = backbone

        self.taskhead = taskhead

        self._optimizer = optimizer

    def forward(self, x):
        with torch.no_grad():
            x = self.preprocess(x)
        print(f"1. {x.shape}")
        features = self.backbone(x, return_nlc=False)[0]
        print(f"2. {features.shape}")
        frame_outputs = self.taskhead(features)

        return frame_outputs

    def training_step(self, batch: dict, batch_idx: int):
        forcing, sol = batch["forcing"], batch["solution"]
        outputs = self(forcing)

        total_loss = self.taskhead.loss(outputs, sol)

        self.log("train_loss", total_loss, on_step=True, on_epoch=True, sync_dist=True)
        return total_loss

    def validation_step(self, batch: dict, batch_idx: int):
        forcing, sol = batch["forcing"], batch["solution"]
        outputs = self(forcing)

        total_loss = self.taskhead.loss(outputs, sol)

        self.log("val_loss", total_loss, on_step=True, on_epoch=True, sync_dist=True)
        return total_loss

    # def on_train_start(self):
    #     for param_group in self.optimizers().param_groups:
    #         print(f"Param group LR: {param_group['lr']}")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.taskhead.parameters(), lr=0.00001, weight_decay=0.01
        )
        return optimizer
