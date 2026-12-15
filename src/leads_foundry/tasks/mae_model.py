import torch
import torch.nn as nn
from lightly.models.modules import MAEDecoderTIMM
from lightly.models import utils as lightly_utils

from typing import List, Union, Tuple, Optional, Dict, Any

from leads_foundry import TaskHead, Tokenizer, Task, TaskPreprocess, Backbone
from leads_foundry.utils.mae import priority_masking
from leads_foundry.utils.normalizer import REVin
from leads_foundry import Normalizer
from leads_foundry.utils.batch import FieldSpec, select

# TODO: this should probably be refactored into a utils?
from leads_foundry.tasks.cnn_segmentation import RelativeL2Loss

"""
Main definitions of the MAE pretrain and finetune process
"""


class MAEPreprocess(TaskPreprocess):
    """
    MAE Preprocess which can be passed directly into the backbone transformer
    """

    def __init__(
        self,
        patch_size: int = 8,
        mask_ratio: float = 0.75,
        normalizer: Normalizer | None = None,
        no_priority: bool = True,
    ):
        super(MAEPreprocess, self).__init__()

        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.normalizer = normalizer if normalizer is not None else REVin()
        self.no_priority = no_priority

    def forward(
        self, images: torch.Tensor, **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Applies normalization then priority masking.
        Loss is computed in normalized space so no denormalization is needed in the head.
        """
        assert images.ndim == 4, "Data is the wrong dimensions"

        images, norm_stats = self.normalizer(images)

        idx_encode, idx_decode, idx_discard = priority_masking(
            images, self.patch_size, self.mask_ratio, no_priority=self.no_priority
        )

        return images, {
            "images": images,
            "idx_encode": idx_encode,
            "idx_decode": idx_decode,
            "idx_discard": idx_discard,
            **norm_stats,
        }


class MAEHead(TaskHead):
    """
    MAEHead reconstructs masked image patches from the encoder's latent patch tokens.
      1. receives encoded visible-patch tokens from the backbone,
      2. inserts them into a full decoder token sequence along with learned mask tokens,
      3. runs a lightweight MAE decoder,
      4. predicts pixel values only for the masked patch positions,
      5. compares those predictions to the corresponding ground-truth image patches.
    """

    def __init__(
        self,
        tile_size: int,
        patch_size: int = 8,
        embed_dim: int = 512,
        in_chans: int = 768,
        decoder_depth: int = 1,
        decoder_dim: int = 512,
        loss_type="l2",
    ):
        super(MAEHead, self).__init__()
        self.class_token = True
        self.patch_size = patch_size
        self.sequence_length = (  # This is the number of **total** patches calculated on square image
            tile_size * tile_size // (self.patch_size * self.patch_size)
        )

        # Decoder currently hardcoded; some stuff shouldn't be exposed
        self.decoder = MAEDecoderTIMM(
            num_patches=self.sequence_length,
            patch_size=self.patch_size,
            embed_dim=embed_dim,
            decoder_embed_dim=decoder_dim,
            decoder_depth=decoder_depth,
            decoder_num_heads=16,
            in_chans=in_chans,
            mlp_ratio=4.0,
            proj_drop_rate=0.0,
            attn_drop_rate=0.0,
        )

        self.criterion = (
            nn.SmoothL1Loss() if loss_type.lower() == "l1" else nn.MSELoss()
        )

    def forward(
        self, latent: torch.Tensor, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            latent: Encoded latent representation from backbone (B, L, C)
            **kwargs: Auxiliary data including:
                - idx_keep: Indices of visible patches
                - idx_mask: Indices of masked patches
                - images: Original images for computing reconstruction target
        """
        idx_encode = kwargs["idx_encode"]  # Correspond to idx_keep in the past
        idx_decode = kwargs["idx_decode"]  # Correspond to idx_mask in the past
        images = kwargs[
            "images"
        ]  # Passed in from MAEPreprocess (TODO: change to be more descriptive)

        # Build decoder input
        batch_size = latent.shape[0]
        x_decode = self.decoder.embed(latent)

        # TODO: write a test for OBO error; this seems to work but Claude is freaking out; I'll write a test later but it seems to be fine.
        #  The decoder buffer is built with sequence_length + 1 (class token at position 0), and idx_encode is used to insert into it — so those indices should be cls-offset (patch i at index i+1). But then target = get_at_index(patches, idx_decode) uses the same indices on patchify output, which has no class token. Lightly's reference MAE does get_at_index(patches, idx_mask - 1) for exactly this reason. Both usages can't be right with the same index arrays: either targets are shifted by one patch relative to predictions, or your visible tokens land under wrong decoder pos-embeds. A one-patch pred/target shift would produce exactly your symptom — the model can only fit the correlated part of the neighboring patch, so it outputs an attenuated, blurry estimate that reads as "predicting the mean." Write the OBO test: patchify a ramp image, check x_pred's target positions match spatially.
        x_masked = lightly_utils.repeat_token(
            self.decoder.mask_token,
            (
                batch_size,
                self.sequence_length + 1,  # Add 1 because decoder assumes class token
            ),
        )

        # Insert the encoded visible tokens into their original positions
        x_masked = lightly_utils.set_at_index(
            x_masked, idx_encode, x_decode.type_as(x_masked)
        )

        # Decoder forward pass
        x_decoded = self.decoder.decode(x_masked)

        # Predict pixel values for masked tokens
        x_pred = lightly_utils.get_at_index(x_decoded, idx_decode)
        x_pred = self.decoder.predict(x_pred)

        # Compute target patches
        patches = lightly_utils.patchify(images, self.patch_size)
        target = lightly_utils.get_at_index(patches, idx_decode)

        return (x_pred, target)  # Return as tuple for loss computation

    def loss(
        self, output: Tuple[torch.Tensor, torch.Tensor], _: torch.Tensor
    ) -> torch.Tensor:
        x_pred, target = output
        loss = self.criterion(x_pred, target)
        return loss


from lightning.pytorch.utilities.rank_zero import rank_zero_only
class MAETask(Task):
    """
    Simple Task for MAE pretraining.

    The task does not assume a batch structure; ``input_key`` is a field spec
    (see :mod:`leads_foundry.utils.batch`) saying where the input lives in
    whatever the DataModule yields. MAE is self-supervised, so no target is read
    from the batch: the head builds its target from the unmasked input patches.

    Args:
        input_key: Field(s) fed to the model. ``"forcing"`` (default) for the
            Allen-Cahn style dict batches, ``0`` for ``(input, target)`` tuple
            batches, ``[[0, 0], [0, 3]]`` to pass several fields as a tuple.
    """

    def __init__(
        self,
        backbone: Backbone,
        taskhead: Union[TaskHead, List[TaskHead]],
        tokenizer: Tokenizer | None = None,
        preprocess: TaskPreprocess | list[TaskPreprocess] | None = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        input_key: FieldSpec = "forcing",
        **kwargs,
    ):
        super().__init__(
            backbone=backbone,
            taskhead=taskhead,
            tokenizer=tokenizer,
            preprocess=preprocess,
            **kwargs,
        )
        self.optimizer = optimizer  # super().__init__()
        self.input_key = input_key

    def _step_loss(self, batch: Any):
        outputs = self.forward(select(batch, self.input_key))

        total_loss = 0
        for output, head in zip(outputs, self.taskhead):
            # No label in MAE: the head's output already carries its own target
            total_loss += head.loss(output, None)  # type: ignore # TODO: unsure how to make PyLance know that this is correct
        return total_loss

    def training_step(self, batch: Any, batch_idx: int):
        total_loss = self._step_loss(batch)
        self.log("train_loss", total_loss, on_step=True, on_epoch=True, sync_dist=True)
        return total_loss

    def validation_step(self, batch: Any, batch_idx: int):
        total_loss = self._step_loss(batch)

        # Log validation loss
        self.log(
            "val_loss",
            total_loss,
            on_step=False,  # usually log only per epoch for validation
            on_epoch=True,
            sync_dist=True,  # needed if using DDP/multi-GPU
        )

        return total_loss


class ACFinetune(Task):
    """
    Sample task for AC finetuning; can be a template for all static problems
    """

    def __init__(
        self,
        backbone: Backbone,
        taskhead: Union[TaskHead, List[TaskHead]],
        tokenizer: Tokenizer | None = None,
        preprocess: TaskPreprocess | list[TaskPreprocess] | None = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        **kwargs,
    ):
        super().__init__(
            backbone=backbone,
            taskhead=taskhead,
            tokenizer=tokenizer,
            preprocess=preprocess,
            **kwargs,
        )
        self.optimizer = optimizer  # super().__init__()

    def training_step(self, batch: dict, batch_idx: int):
        forcing, sol = batch["forcing"], batch["solution"]

        if "bc" in batch:
            model_input = torch.cat([forcing, batch["bc"]], dim=1)
        else:
            model_input = forcing

        outputs = self.forward(model_input)

        total_loss = 0
        for output, head in zip(outputs, self.taskhead):
            total_loss += head.loss(output, sol, forcing=forcing)  # type: ignore

        self.log("train_loss", total_loss, on_step=True, on_epoch=True, sync_dist=True)
        return total_loss

    def validation_step(self, batch: dict, batch_idx: int):
        forcing, sol = batch["forcing"], batch["solution"]

        if "bc" in batch:
            model_input = torch.cat([forcing, batch["bc"]], dim=1)
        else:
            model_input = forcing

        outputs = self.forward(model_input)

        total_loss = 0
        for output, head in zip(outputs, self.taskhead):
            total_loss += head.loss(output, sol, forcing=forcing)  # type: ignore

            # It's good to log the relative L2 throughout training
            rel_l2 = RelativeL2Loss()(output, sol)
            self.log(
                "correct_val_rel_l2",
                rel_l2,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

            if hasattr(head, "compute_physics_metrics"):
                for name, val in head.compute_physics_metrics(
                    output, sol, forcing
                ).items():
                    self.log(
                        f"val_{name}", val, on_step=False, on_epoch=True, sync_dist=True
                    )

        self.log("val_loss", total_loss, on_step=True, on_epoch=True, sync_dist=True)
        return total_loss
