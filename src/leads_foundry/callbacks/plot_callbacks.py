import io
import torch
import matplotlib.pyplot as plt
import numpy as np
from lightning.pytorch import Callback
import matplotlib
from lightning.pytorch.loggers import MLFlowLogger, CSVLogger
from PIL import Image


class BasicPlotCallback(Callback):
    def __init__(self, every_n_steps: int = 1000):
        super().__init__()
        self.every_n_steps = every_n_steps

    def _run_inference(self, pl_module, batch):
        device = pl_module.device
        forcing, sol = batch["forcing"].to(device), batch["solution"].to(device)

        if "bc" in batch:
            # This is a bit old for now;
            model_input = torch.cat([forcing, batch["bc"].to(device)], dim=1)
        else:
            model_input = forcing

        with torch.no_grad():
            sol_pred = pl_module(model_input)[0]

        return forcing, sol, sol_pred

    def _make_figure(self, forcing, sol, sol_pred):
        x_np = forcing[0].detach().cpu().squeeze().numpy()
        y_pred_np = sol_pred[0].detach().cpu().squeeze().numpy()
        y_true_np = sol[0].detach().cpu().squeeze().numpy()

        err_np = np.abs(y_pred_np - y_true_np)

        # L2 errors
        l2 = np.linalg.norm(y_pred_np - y_true_np)
        rel_l2 = l2 / (np.linalg.norm(y_true_np) + 1e-10)

        matplotlib.use("agg")
        fig, axs = plt.subplots(1, 4, figsize=(18, 4))
        fig.suptitle(
            f"Abs L2 error: {l2:.4e}; Relative L2 error: {rel_l2:.4e}",
            fontsize=12,
            y=1.01,
        )

        # Shared colormap limits for input/pred/true
        sol_min = min(y_pred_np.min(), y_true_np.min())
        sol_max = max(y_pred_np.max(), y_true_np.max())

        im0 = axs[0].imshow(x_np, cmap="jet")
        axs[0].set_title("input (forcing)")
        fig.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

        im1 = axs[1].imshow(y_true_np, cmap="jet", vmin=sol_min, vmax=sol_max)
        axs[1].set_title("true")
        fig.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

        im2 = axs[2].imshow(y_pred_np, cmap="jet", vmin=sol_min, vmax=sol_max)
        axs[2].set_title("prediction")
        fig.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

        im3 = axs[3].imshow(err_np, cmap="jet")
        axs[3].set_title("pointwise |error|")
        fig.colorbar(im3, ax=axs[3], fraction=0.046, pad=0.04)

        fig.tight_layout()
        return fig, rel_l2

    def _log_figure(self, trainer, _, fig, filename):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf)

        for logger in trainer.loggers:
            if isinstance(logger, CSVLogger):
                continue
            if hasattr(logger, "experiment") and hasattr(
                logger.experiment, "log_image"
            ):
                logger.experiment.log_image(logger.run_id, img, filename)

        buf.close()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        global_step = trainer.global_step
        if global_step % self.every_n_steps != 0:
            return

        was_training = pl_module.training
        pl_module.eval()
        forcing, sol, sol_pred = self._run_inference(pl_module, batch)
        fig, rel_l2 = self._make_figure(forcing, sol, sol_pred)

        # Also log scalar
        for logger in trainer.loggers:
            if hasattr(logger, "log_metrics"):
                logger.log_metrics({"train/rel_l2_error": rel_l2}, step=global_step)

        self._log_figure(
            trainer, pl_module, fig, f"prediction_plot_step_{global_step:06d}.png"
        )
        pl_module.train(was_training)

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        if batch_idx != 0:
            return

        # Restore the mode we found the module in: during validation it is
        # already in eval mode, and switching it to train() here left BatchNorm
        # using batch statistics (and dropout active) for every remaining val
        # batch, silently deflating the logged val_loss.
        was_training = pl_module.training
        pl_module.eval()
        forcing, sol, sol_pred = self._run_inference(pl_module, batch)
        fig, rel_l2 = self._make_figure(forcing, sol, sol_pred)

        for logger in trainer.loggers:
            if hasattr(logger, "log_metrics"):
                logger.log_metrics(
                    {"val/rel_l2_error": rel_l2}, step=trainer.global_step
                )

        self._log_figure(trainer, pl_module, fig, "validation_plot.png")
        pl_module.train(was_training)


class ARPlotCallback(Callback):
    def __init__(self, every_n_epochs: int = 1):
        super().__init__()
        self.every_n_epochs = every_n_epochs

    def on_train_epoch_start(self, trainer, pl_module):
        """
        Standard callback which plots the ut and ut+1 on the same plot
        """
        epoch = trainer.current_epoch

        if epoch % self.every_n_epochs != 0:
            return

        # Restore the entry mode: Lightning only re-calls .train() at the end of
        # a validation pass, so an unrestored eval() here would leave the model
        # training in eval mode (dropout off, frozen BatchNorm) until then.
        was_training = pl_module.training
        pl_module.eval()
        device = pl_module.device

        batch = next(iter(trainer.datamodule.train_dataloader()))
        ut, ut_p1 = batch
        ut = ut.to(device)
        ut_p1 = ut_p1.to(device)

        with torch.no_grad():
            sol_pred = pl_module(ut)

        # Detach CPU arrays
        x_np = ut[0].detach().cpu().squeeze().numpy()
        y_pred_np = sol_pred[0][0].detach().cpu().squeeze().numpy()
        y_true_np = ut_p1[0].detach().cpu().squeeze().numpy()

        matplotlib.use("agg")

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].plot(x_np.T)
        axs[0].set_title("input")
        axs[1].plot(y_pred_np.T)
        axs[1].set_title("prediction")
        axs[2].plot(y_true_np.T)
        axs[2].set_title("true")

        # Convert fig to PNG bytes
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)

        img = Image.open(buf)

        for logger in trainer.loggers:
            # Skip CSVLogger as it doesn't support images
            if isinstance(logger, CSVLogger):
                continue

            if isinstance(logger, MLFlowLogger):
                logger.experiment.log_image(
                    logger.run_id,
                    img,
                    f"prediction_plot_epoch_{epoch:04d}.png",
                )

        buf.close()
        pl_module.train(was_training)
