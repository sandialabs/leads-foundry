# Simple linear warmup callback
from lightning.pytorch.callbacks import Callback


class WarmupCallback(Callback):
    def __init__(self, warmup_steps: int = 1000, start_factor: float = 0.01):
        self.warmup_steps = warmup_steps
        self.start_factor = start_factor
        self._target_lrs = None

    def on_train_start(self, trainer, pl_module):
        # snapshot AFTER LLRD has set per-group lrs, so warmup composes with it
        # Supposedly, since llrd uses on_fit_start, it runs before on_train_start
        # So this modifies
        opt = trainer.optimizers[0]
        self._target_lrs = [g["lr"] for g in opt.param_groups]

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        step = trainer.global_step
        if step >= self.warmup_steps:
            return
        f = self.start_factor + (1 - self.start_factor) * step / self.warmup_steps
        for g, lr in zip(trainer.optimizers[0].param_groups, self._target_lrs):
            g["lr"] = f * lr
