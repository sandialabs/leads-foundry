from lightning.pytorch.callbacks import Callback


class PhysicsLossAnnealer(Callback):
    """Linearly anneals physics_weight on AllenCahnHead from 0 -> 1."""

    def __init__(
        self,
        anneal_steps: int = 2000,
        start_step: int = 1000,
        physics_head_index: int = 0,
    ):
        """
        Args:
            anneal_steps: Number of global steps to go from 0 -> 1.
            start_step: Global step at which to begin annealing.
        """
        self.anneal_steps = anneal_steps
        self.start_step = start_step
        self.physics_head_index = physics_head_index

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        head = pl_module.taskhead[self.physics_head_index]

        step = trainer.global_step
        if step < self.start_step:
            weight = 0.0
        elif step >= self.start_step + self.anneal_steps:
            weight = 1.0
        else:
            weight = (step - self.start_step) / self.anneal_steps

        head.physics_weight = weight
        pl_module.log("physics_weight", weight, on_step=True)
