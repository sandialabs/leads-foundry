from lightning.pytorch.callbacks import Callback
import torch
import torch.nn as nn


class InflateInputChannels(Callback):
    """Inflate pretrained single-channel weights to multi-channel."""

    def __init__(self, target_channels: int, mode: str = "zero"):
        """
        Args:
            target_channels: Number of input channels the model expects
            mode: 'zero' (new channels start silent) or 'replicate' (copy weights)
        """
        super().__init__()
        self.target_channels = target_channels
        self.mode = mode

    def on_fit_start(self, trainer, pl_module):
        # Find the patch embedding weight
        # This is very specific: TODO: change so that the weight name is passed in
        weight = pl_module.backbone._model.patch_embed.proj.weight
        current_channels = weight.shape[1]

        if current_channels == self.target_channels:
            return  # nothing to do

        if current_channels != 1:
            raise ValueError(
                f"InflateInputChannels expects pretrained weights with 1 input channel, "
                f"got {current_channels}"
            )

        with torch.no_grad():
            if self.mode == "zero":
                new_weight = torch.cat(
                    [
                        weight,
                        torch.zeros(
                            weight.shape[0],
                            self.target_channels - 1,
                            *weight.shape[2:],
                            device=weight.device,
                            dtype=weight.dtype,
                        ),
                    ],
                    dim=1,
                )
            elif self.mode == "replicate":
                new_weight = (
                    weight.repeat(1, self.target_channels, 1, 1) / self.target_channels
                )
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

            pl_module.backbone._model.patch_embed.proj.weight = nn.Parameter(new_weight)
