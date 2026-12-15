# Generated with claude
import torch
import matplotlib.pyplot as plt
import numpy as np
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import MLFlowLogger, CSVLogger

from leads_foundry.utils.batch import select


class MAEVisualizationCallback(Callback):
    """Visualize MAE reconstruction process during training.

    Args:
        log_every_n_steps: How frequently to log visualizations
        num_samples: Number of random samples to visualize per logging step
        patch_size: Size of patches for visualization
    """

    def __init__(
        self, log_every_n_steps: int = 5000, num_samples: int = 4, patch_size: int = 8
    ):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.num_samples = num_samples
        self.patch_size = patch_size

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Log visualizations every n training steps."""
        if trainer.global_step % self.log_every_n_steps != 0:
            return

        # Get a batch from validation dataloader
        val_dataloaders = trainer.val_dataloaders
        if not isinstance(val_dataloaders, list):  # Hmm, I don't think this work well
            val_dataloaders = [val_dataloaders]
        # print(f'{trainer.val_dataloaders} {len()}',flush=True)

        for dataset_idx, val_dataloader in enumerate(val_dataloaders):
            batch = next(iter(val_dataloader))
            # Read the same field the model trains on (MAETask.input_key)
            input_key = getattr(pl_module, "input_key", "forcing")
            forcing = select(batch, input_key).to(pl_module.device)

            # Randomly select samples to visualize
            batch_size = forcing.shape[0]
            indices = torch.randperm(batch_size)[: self.num_samples]
            forcing_subset = forcing[indices]

            # Run through model to get reconstructions
            was_training = pl_module.training
            pl_module.eval()
            with torch.no_grad():
                # Get preprocessing output with masking info
                preprocessed, aux = pl_module.preprocess(forcing_subset)

                # Tokenize and run through backbone
                tokenized, aux_tok = pl_module.tokenizer(preprocessed, **aux)
                latents, aux_latent = pl_module.backbone(tokenized, **aux_tok)

                # Get reconstruction from head
                outputs = pl_module.taskhead[0](latents, **aux_latent)
                predictions, targets = outputs

            pl_module.train(was_training)

            assert forcing_subset.shape == preprocessed.shape, (
                "Preprocessing should not effect shape for this simple case"
            )

            # Create visualization
            fig = self._create_visualization(
                preprocessed,
                aux["idx_encode"],
                aux["idx_decode"],
                predictions,
                targets,
            )

            # Log to MLFlow
            for logger in trainer.loggers:
                # Skip CSVLogger as it doesn't support images
                if isinstance(logger, CSVLogger):
                    continue

                if isinstance(logger, MLFlowLogger):
                    logger.experiment.log_figure(
                        logger.run_id,
                        fig,
                        f"mae_reconstruction_dataset{dataset_idx}_step_{trainer.global_step:06d}.png",
                    )

            plt.close(fig)

    def _create_visualization(
        self,
        original_images: torch.Tensor,
        idx_encode: torch.Tensor,
        idx_decode: torch.Tensor,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ):
        """Create visualization figure with consistent color scaling."""
        num_samples = original_images.shape[0]
        fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))

        if num_samples == 1:
            axes = axes[np.newaxis, :]

        for i in range(num_samples):
            # Original image
            orig_img = original_images[i, 0].cpu().numpy()

            # Get global min/max for consistent color scaling
            vmin, vmax = orig_img.min(), orig_img.max()

            im = axes[i, 0].imshow(orig_img, cmap="jet", vmin=vmin, vmax=vmax)
            axes[i, 0].set_title("Original (normalized)")
            axes[i, 0].axis("off")
            fig.colorbar(im, ax=axes[i, 0], fraction=0.046, pad=0.04)

            # Masked image (visible patches only)
            masked_img = self._create_masked_image(
                orig_img, idx_encode[i], idx_decode[i]
            )
            im = axes[i, 1].imshow(masked_img, cmap="jet", vmin=vmin, vmax=vmax)
            axes[i, 1].set_title("Masked Input (normalized)")
            axes[i, 1].axis("off")
            fig.colorbar(im, ax=axes[i, 1], fraction=0.046, pad=0.04)

            # Reconstruction
            reconstructed = self._create_reconstructed_image(
                orig_img, idx_encode[i], idx_decode[i], predictions[i]
            )
            im = axes[i, 2].imshow(reconstructed, cmap="jet", vmin=vmin, vmax=vmax)
            axes[i, 2].set_title("Reconstruction (normalized)")
            axes[i, 2].axis("off")
            fig.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.04)

            # Full reconstruction (visible + predicted)
            full_recon = self._create_full_reconstruction(
                orig_img, idx_encode[i], idx_decode[i], predictions[i]
            )
            im = axes[i, 3].imshow(full_recon, cmap="jet", vmin=vmin, vmax=vmax)
            axes[i, 3].set_title("Full Reconstruction (normalized)")
            axes[i, 3].axis("off")
            fig.colorbar(im, ax=axes[i, 3], fraction=0.046, pad=0.04)

        plt.tight_layout()
        return fig

    def _create_masked_image(
        self, image: np.ndarray, idx_encode: torch.Tensor, idx_decode: torch.Tensor
    ) -> np.ndarray:
        """Create image with masked patches set to zero/gray."""
        H, W = image.shape
        patches_per_side = H // self.patch_size

        masked = image.copy()

        # Set masked patches to mean value
        mask_value = image.mean()
        visible = set(idx_encode.cpu().numpy().tolist())
        for idx in range(patches_per_side**2):
            if idx in visible:
                continue
            row = idx // patches_per_side
            col = idx % patches_per_side
            masked[
                row * self.patch_size : (row + 1) * self.patch_size,
                col * self.patch_size : (col + 1) * self.patch_size,
            ] = mask_value

        return masked

    def _create_reconstructed_image(
        self,
        original: np.ndarray,
        idx_encode: torch.Tensor,
        idx_decode: torch.Tensor,
        predictions: torch.Tensor,
    ) -> np.ndarray:
        """Show only the reconstructed masked regions."""
        H, W = original.shape
        patches_per_side = H // self.patch_size

        reconstructed = np.ones_like(original) * original.mean()

        # Fill in predicted patches
        pred_patches = (
            predictions.reshape(-1, self.patch_size, self.patch_size).cpu().numpy()
        )
        for patch_idx, img_idx in enumerate(idx_decode.cpu().numpy()):
            row = img_idx // patches_per_side
            col = img_idx % patches_per_side
            reconstructed[
                row * self.patch_size : (row + 1) * self.patch_size,
                col * self.patch_size : (col + 1) * self.patch_size,
            ] = pred_patches[patch_idx]

        return reconstructed

    def _create_full_reconstruction(
        self,
        original: np.ndarray,
        idx_encode: torch.Tensor,
        idx_decode: torch.Tensor,
        predictions: torch.Tensor,
    ) -> np.ndarray:
        """Combine visible patches from original with reconstructed patches."""
        H, W = original.shape
        patches_per_side = H // self.patch_size

        # Start with original image
        full = original.copy()

        # Overwrite masked regions with predictions
        pred_patches = (
            predictions.reshape(-1, self.patch_size, self.patch_size).cpu().numpy()
        )
        for patch_idx, img_idx in enumerate(idx_decode.cpu().numpy()):
            row = img_idx // patches_per_side
            col = img_idx % patches_per_side
            full[
                row * self.patch_size : (row + 1) * self.patch_size,
                col * self.patch_size : (col + 1) * self.patch_size,
            ] = pred_patches[patch_idx]

        return full
