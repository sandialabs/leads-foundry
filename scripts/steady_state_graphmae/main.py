"""Graph-MAE (from ../hyperelasticity_graphmae) on the steady-state
-Delta u + u^3 = f dataset.

The 128x128 grid is treated as a fixed triangulated mesh (two triangles per
cell) so the MeshMAE / EncoderFieldHead stack runs unchanged:

* `LitGridMAE`  - pretrain: masked patch reconstruction of the forcing f.
* `LitGridPred` - finetune: f -> u with a per-vertex head on the encoder,
  optionally initialised from a `LitGridMAE` checkpoint.

Mirrors scripts/demo/ablation-studies (temporal branch): same data, same
IQR-with-rolloff input normalization, rel-L2 finetuning loss, OOD test on
ood_poly. See run_sweep.py for the experiment grid.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Callable

import lightning.pytorch as L
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.loggers import MLFlowLogger
from torch import Tensor

from leads_foundry.utils.mae import iqr_with_rolloff

# The model lives in ../hyperelasticity_graphmae/main.py; load it under its own
# module name so it doesn't collide with this file's `main`.
_GRAPHMAE_PATH = (
    Path(__file__).resolve().parent.parent / "hyperelasticity_graphmae" / "main.py"
)
if "hyperelasticity_graphmae" in sys.modules:  # LightningCLI re-imports this file as `main`
    gm = sys.modules["hyperelasticity_graphmae"]
else:
    _spec = importlib.util.spec_from_file_location("hyperelasticity_graphmae", _GRAPHMAE_PATH)
    gm = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = gm  # dataclasses need the module registered
    _spec.loader.exec_module(gm)

MeshMAE = gm.MeshMAE
EncoderFieldHead = gm.EncoderFieldHead
FixedMesh = gm.FixedMesh
vertex_token_index = gm.vertex_token_index

GRID = 128  # u.npy / f.npy are (GRID, GRID)


def grid_mesh(n: int = GRID, patch_size: int = 32) -> FixedMesh:
    """Triangulated n x n grid on [-1, 1]^2. Node id = i * n + j matches
    `field.reshape(-1)` for a field indexed [i, j]."""
    xs = torch.linspace(-1, 1, n)
    pos = torch.stack(torch.meshgrid(xs, xs, indexing="ij"), dim=-1).reshape(-1, 2)

    idx = torch.arange(n * n).view(n, n)
    a, b = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    c, d = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    faces = torch.cat([torch.stack([a, b, d], 1), torch.stack([a, d, c], 1)])
    return FixedMesh.from_faces(pos, faces, patch_size=patch_size)


def build_mae(mesh: FixedMesh, mask_ratio: float, lambda_geom: float) -> MeshMAE:
    # Same architecture as hyperelasticity_graphmae.LitMeshMAE
    return MeshMAE(
        num_fields=1,
        dim=384,
        depth=8,
        num_heads=6,
        window=256,
        global_every=3,
        dec_dim=192,
        dec_depth=4,
        dec_num_heads=6,
        patch_size_max=mesh.patch_size,
        mask_ratio=mask_ratio,
        lambda_geom=lambda_geom,
    )


class _GridModule(L.LightningModule):
    """Shared mesh handling, input normalization and optimizer."""

    def __init__(
        self, lr: float, weight_decay: float, warmup_steps: int, patch_size: int,
        schedule: str = "cosine",
    ):
        super().__init__()
        assert schedule in ("cosine", "constant"), schedule
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.schedule = schedule
        self._mesh = grid_mesh(GRID, patch_size)

    @property
    def mesh(self) -> FixedMesh:
        # FixedMesh is a plain dataclass, not module state; follow the module
        # device lazily so fit/validate/test all work.
        if self._mesh.pos.device != self.device:
            self._mesh = self._mesh.to(self.device)
        return self._mesh

    def to_rows(self, x: Tensor) -> Tensor:
        """(B, 1, H, W) grid field -> IQR-normalized (B, N, 1) node rows."""
        return iqr_with_rolloff(x, 10.0).flatten(2).transpose(1, 2)

    def mesh_batch(self, forcing: Tensor):
        return self.mesh.batch((self.to_rows(forcing),))

    def optim_parameters(self):
        return self.parameters()

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.optim_parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        if self.schedule == "constant":
            # As the ablation-studies finetune: plain AdamW, no scheduler
            return opt
        total = max(self.trainer.max_steps, 1)
        warmup = self.warmup_steps

        def factor(step):
            w = min(1.0, (step + 1) / warmup) if warmup > 0 else 1.0
            return w * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step"},
        }


class LitGridMAE(_GridModule):
    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 0.05,
        warmup_steps: int = 500,
        patch_size: int = 32,
        mask_ratio: float = 0.5,
        lambda_geom: float = 1.0,
        n_eval_masks: int = 4,
    ):
        super().__init__(lr, weight_decay, warmup_steps, patch_size)
        self.save_hyperparameters()
        self.model = build_mae(self._mesh, mask_ratio, lambda_geom)
        self.n_eval_masks = n_eval_masks

    def training_step(self, batch, _):
        out = self.model(self.mesh_batch(batch["forcing"]))
        self.log("train_loss", out["loss"], prog_bar=True)
        self.log("train_loss_fields", out["loss_fields"])
        self.log("train_loss_geom", out["loss_geom"])
        return out["loss"]

    def validation_step(self, batch, _):
        # Average over several fixed masks for a stable held-out number.
        mb = self.mesh_batch(batch["forcing"])
        outs = [
            self.model(mb, generator=torch.Generator(device=self.device).manual_seed(s))
            for s in range(self.n_eval_masks)
        ]
        loss = torch.stack([o["loss"] for o in outs]).mean()
        fields = torch.stack([o["loss_fields"] for o in outs]).mean()
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        self.log("val_loss_fields", fields, sync_dist=True)


class LitGridPred(_GridModule):
    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 0.05,
        warmup_steps: int = 500,
        patch_size: int = 32,
        pretrained_ckpt: str | None = None,
        freeze_encoder: bool = False,
        loss_type: str = "rel_l2",
        schedule: str = "cosine",
    ):
        super().__init__(lr, weight_decay, warmup_steps, patch_size, schedule)
        self.save_hyperparameters()
        self.model = build_mae(self._mesh, mask_ratio=0.5, lambda_geom=1.0)
        self.head = EncoderFieldHead(self.model, 1, freeze_encoder=freeze_encoder)
        self.pretrained_ckpt = pretrained_ckpt
        self.freeze_encoder = freeze_encoder
        self.loss_type = loss_type

    def on_fit_start(self):
        # Only on a fresh run: when resuming, Lightning has already restored
        # the finetuned weights before this hook.
        if self.pretrained_ckpt and self.trainer.ckpt_path is None:
            ckpt = torch.load(self.pretrained_ckpt, map_location=self.device, weights_only=False)
            sd = {
                k.removeprefix("model."): v
                for k, v in ckpt["state_dict"].items()
                if k.startswith("model.")
            }
            self.model.load_state_dict(sd)
            print(f"Loaded pretrained MeshMAE from {self.pretrained_ckpt}")

    def optim_parameters(self):
        # The MAE decoder is unused downstream; keep it out of the optimizer.
        params = list(self.head.head_parameters())
        if not self.freeze_encoder:
            params += list(self.head.encoder_parameters())
        return params

    def forward(self, forcing: Tensor) -> Tensor:
        """(B, 1, H, W) forcing -> (B, 1, H, W) predicted u."""
        b = forcing.shape[0]
        out = self.head(self.mesh_batch(forcing)).view(b, self.mesh.num_nodes)
        out = self.mesh.restore(out.T).T  # mesh order -> grid order
        return out.reshape(b, 1, GRID, GRID)

    @staticmethod
    def rel_l2(pred: Tensor, target: Tensor) -> Tensor:
        num = (pred - target).flatten(1).norm(dim=1)
        den = target.flatten(1).norm(dim=1).clamp(min=1e-8)
        return (num / den).mean()

    def _loss(self, pred, target):
        if self.loss_type == "rel_l2":
            return self.rel_l2(pred, target)
        return F.mse_loss(pred, target)

    def training_step(self, batch, _):
        loss = self._loss(self(batch["forcing"]), batch["solution"])
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def _eval(self, batch, stage):
        pred, sol = self(batch["forcing"]), batch["solution"]
        self.log(f"{stage}_loss", self._loss(pred, sol), prog_bar=True, sync_dist=True)
        self.log(f"{stage}_rel_l2", self.rel_l2(pred, sol), sync_dist=True)
        self.log(f"{stage}_mse", F.mse_loss(pred, sol), sync_dist=True)

    def validation_step(self, batch, _):
        self._eval(batch, "val")

    def test_step(self, batch, _):
        self._eval(batch, "test")


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def plotRecon(pl_module: LitGridMAE, batch, mask_seed: int = 0):
    """Normalized forcing, MAE composite reconstruction, and masked patches
    for the first sample of `batch`."""
    mesh = pl_module.mesh
    mb = pl_module.mesh_batch(batch["forcing"][:1])
    gen = torch.Generator(device=pl_module.device).manual_seed(mask_seed)
    out = pl_module.model(mb, generator=gen)

    _, v_pos, slots = vertex_token_index(mb)
    p_max = out["pred_fields"].shape[2]
    recon = out["pred_fields"][0, v_pos, slots.clamp(max=p_max - 1), 0]
    masked = out["mask"][0, v_pos]
    orig = mb.fields[:, 0]
    recon = torch.where(masked & (slots < p_max), recon, orig)

    def grid(v):
        return mesh.restore(v).view(GRID, GRID).float().cpu()

    o, r, m = grid(orig), grid(recon), grid(masked.float())
    vmin, vmax = o.min().item(), o.max().item()
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    ax[0].imshow(o, vmin=vmin, vmax=vmax)
    ax[0].set_title("f (normalized)")
    ax[1].imshow(r, vmin=vmin, vmax=vmax)
    ax[1].set_title("reconstruction")
    ax[2].imshow(m, cmap="gray")
    ax[2].set_title("masked patches")
    return fig


def plotPred(pl_module: LitGridPred, batch):
    """Forcing, true u, predicted u, and error for the first sample."""
    f, u = batch["forcing"][:1], batch["solution"][:1]
    p = pl_module(f)
    panels = [(f, "f"), (u, "u"), (p, "u pred"), (p - u, "error")]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
    for a, (img, title) in zip(ax, panels):
        im = a.imshow(img[0, 0].float().cpu())
        a.set_title(title)
        fig.colorbar(im, ax=a, shrink=0.8)
    return fig


class PlotEveryN(Callback):
    """Log `plotter(pl_module, batch)` to MLflow every `every_n_steps` on a
    fixed validation batch (cached once to avoid respawning loader workers)."""

    def __init__(self, plotter: Callable, every_n_steps: int = 2000):
        super().__init__()
        self.plotter = plotter
        self.every_n_steps = every_n_steps
        self._batch = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if trainer.global_rank != 0 or step % self.every_n_steps:
            return
        if self._batch is None:
            self._batch = next(iter(trainer.datamodule.val_dataloader()))
        b = {k: v.to(pl_module.device) for k, v in self._batch.items()}

        was_training = pl_module.training
        pl_module.eval()
        with torch.no_grad():
            fig = self.plotter(pl_module, b)
        if was_training:
            pl_module.train()

        for logger in trainer.loggers:
            if isinstance(logger, MLFlowLogger):
                logger.experiment.log_figure(
                    logger.run_id, fig, f"{self.plotter.__name__}_step_{step:07d}.png"
                )
        plt.close(fig)


def cli_main():
    torch.set_float32_matmul_precision("high")
    LightningCLI(save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    cli_main()
