import time
from lightning.pytorch.callbacks import Callback


class EpochTimingCallback(Callback):
    """Log epoch and step timing to all loggers."""

    def __init__(self):
        super().__init__()
        self.epoch_start_time = None

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start_time = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        epoch_time = time.time() - self.epoch_start_time

        # Log to all configured loggers (MLFlow, CSV, etc.)
        pl_module.log(
            "time/epoch_seconds",
            epoch_time,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
