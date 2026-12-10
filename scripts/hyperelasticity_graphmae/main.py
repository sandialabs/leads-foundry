from __future__ import annotations
import lightning.pytorch as L
from lightning.pytorch.cli import LightningCLI
import torch
import matplotlib.pyplot as plt
from leads_foundry import TaskHead, Tokenizer, Task, Output, Input
import mlflow
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from dataclasses import dataclass
import math
from torch_geometric.nn import GINEConv
from torch_geometric.utils import scatter, to_dense_batch
from prodigyopt import Prodigy
import numpy as np

import argparse

parser = argparse.ArgumentParser()

parser.add_argument("DATA_H5")

args = parser.parse_args()

def plot_mae_reconstruction(
    batch: MeshPatchBatch,
    output: dict[str, Tensor],
    triangles: np.ndarray | Tensor,
    crop: int = 0,
    field: int = 0,
    dims: tuple[int, int] = (0, 1),
    composite: bool = True,
    cmap: str = "viridis",
    figsize: tuple[float, float] = (10.0, 4.0),
):
    """Side-by-side tripcolor of original vs reconstructed field, with the
    masked patches outlined as boxes on both panels.

    Args:
        batch: the input batch.
        output: dict returned by ``MeshMAE.forward`` on that batch
            (uses ``pred_fields`` and ``mask``).
        triangles: (M, 3) triangle connectivity indexed against the chosen
            crop's vertices in their batch order (crop-local indices).
        crop: which crop of the batch to plot.
        field: which field channel to plot.
        dims: which two coordinate axes to use as x/y.
        composite: if True (classic MAE figure), the right panel shows the
            model prediction on masked patches and the original field on
            visible ones; if False it shows the raw prediction everywhere.
        cmap, figsize: forwarded to matplotlib.

    Returns:
        (fig, (ax_original, ax_reconstruction))
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    with torch.no_grad():
        v_crop, v_pos, slots = vertex_token_index(batch)
        sel = v_crop == crop

        pos = batch.pos[sel][:, list(dims)].cpu().numpy()
        original = batch.fields[sel][:, field].cpu().numpy()

        mask = output["mask"][crop].detach().cpu()  # (T_max,) bool
        pred_fields = output["pred_fields"][crop].detach().cpu()
        p_max = pred_fields.shape[1]

        vp = v_pos[sel].cpu()
        vs = slots[sel].cpu()
        v_masked = mask[vp].numpy()
        has_pred = (vs < p_max).numpy()

        recon = pred_fields[vp, vs.clamp(max=p_max - 1), field].numpy()
        # Slots beyond the head's capacity have no prediction.
        recon[~has_pred] = original[~has_pred]
        if composite:
            recon = np.where(v_masked, recon, original)

        # Bounding boxes of masked patches, in plot coordinates.
        boxes = []
        for t in torch.nonzero(mask).flatten().tolist():
            pv = pos[(vp == t).numpy()]
            if len(pv) == 0:
                continue
            lo, hi = pv.min(axis=0), pv.max(axis=0)
            boxes.append((lo, hi - lo))

    tris = np.asarray(
        triangles.cpu() if isinstance(triangles, Tensor) else triangles
    )
    vmin = min(original.min(), recon.min())
    vmax = max(original.max(), recon.max())

    fig, axes = plt.subplots(
        1, 2, figsize=figsize, sharex=True, sharey=True, layout="constrained"
    )
    for ax, values, title in (
        (axes[0], original, f"original"),
        (axes[1], recon, "reconstruction"),
    ):
        tpc = ax.tripcolor(
            pos[:, 0], pos[:, 1], tris, values,
            shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax,
        )
        for lo, size in boxes:
            ax.add_patch(
                Rectangle(
                    lo, *size, fill=False, edgecolor="red", linewidth=1.0
                )
            )
        ax.set_title(title)
        ax.set_aspect("equal")
    fig.colorbar(tpc, ax=axes, shrink=0.9)
    return fig, axes


def plotPred(trainer, pl_module, field: int = 0, dims: tuple[int, int] = (0, 1),
              crop: int = 0, mask_seed: int = 0):
    """Comparison plot of an original field and its MAE reconstruction, with
    everything pulled from the Lightning objects. Returns a matplotlib Figure.

    Callable directly as a Lightning plotting hook ``plot_pred(trainer,
    pl_module)`` (the extra arguments have defaults).

    Expects on ``pl_module``:
        model: the ``MeshMAE``.
        mesh:  the ``FixedMesh`` used to build batches (already on device).
        faces: (num_faces, k) triangle connectivity in the original node
            order; remapped here to the mesh's node order for tripcolor.
    The held-out sample is the first batch of the trainer's validation
    dataloader (falling back to the training dataloader). A fixed ``mask_seed``
    keeps the masked patches identical across epochs so figures are
    comparable.
    """
    mesh, model, faces = pl_module.mesh, pl_module.model, pl_module.faces_orig
    device = pl_module.device

    dl = trainer.val_dataloaders or trainer.train_dataloader
    if isinstance(dl, (list, tuple)):
        dl = dl[0]
    rows = [t.to(device) for t in next(iter(dl))] #.to(device)

    # Triangles index original nodes; the batch is in the mesh's node order.
    #inv = torch.empty_like(mesh.order)
    #inv[mesh.order] = torch.arange(mesh.num_nodes, device=mesh.order.device)
    #tris = inv.cpu()[faces.cpu().long()]
    tris = mesh.remap_faces(torch.Tensor(faces)).cpu()

    was_training = pl_module.training
    pl_module.eval()
    batch = mesh.batch(rows)
    gen = torch.Generator(device=device).manual_seed(mask_seed)
    with torch.no_grad():
        out = model(batch, generator=gen)
    fig, _ = plot_mae_reconstruction(batch, out, tris, crop=crop, field=field, dims=dims)
    if was_training:
        pl_module.train()
    return fig


def plotDS(trainer, pl_module, field: int = 0, dims: tuple[int, int] = (0, 1),
               crop: int = 0, mask_seed: int = 0, use_train_data: bool = False):
    """Comparison plot of an original field and its MAE reconstruction, with
    everything pulled from the Lightning objects. Returns a matplotlib Figure.


    Callable directly as a Lightning plotting hook ``plot_pred(trainer,
    pl_module)`` (the extra arguments have defaults).

    Expects on ``pl_module``:
        model: the ``MeshMAE``.
        mesh:  the ``FixedMesh`` used to build batches (already on device).
        faces: (num_faces, k) triangle connectivity in the original node
            order; remapped here to the mesh's node order for tripcolor.
    The held-out sample is the first batch of the trainer's validation
    dataloader (falling back to the training dataloader). A fixed ``mask_seed``
    keeps the masked patches identical across epochs so figures are
    comparable.
    """
    mesh, model, faces, head = pl_module.mesh, pl_module.model, pl_module.faces_orig, pl_module.head
    device = pl_module.device

    dl = trainer.train_dataloader if use_train_data else (trainer.val_dataloaders or trainer.train_dataloader)
    if isinstance(dl, (list, tuple)):
        dl = dl[0]
    rows = [t.to(device) for t in next(iter(dl))] #.to(device)

    # Triangles index original nodes; the batch is in the mesh's node order.
    #inv = torch.empty_like(mesh.order)
    #inv[mesh.order] = torch.arange(mesh.num_nodes, device=mesh.order.device)
    #tris = inv.cpu()[faces.cpu().long()]
    tris = mesh.remap_faces(torch.Tensor(faces)).cpu()

    was_training = pl_module.training
    pl_module.eval()
    batch = mesh.batch(rows)
    with torch.no_grad():
        out_mesh = head(batch).view(rows[1].shape[0], mesh.num_nodes, -1)

    # Reorder the original displacements to match the mesh.pos order
    orig_disp = mesh.reorder_fields(rows[1])

    fig,ax = plt.subplots(1,1,figsize=(8,8))
    ax.triplot((mesh.pos[:,0]+orig_disp[0,:,0]).cpu(),(mesh.pos[:,1]+orig_disp[0,:,1]).cpu(),tris)
    ax.triplot((mesh.pos[:,0]+out_mesh[0][:,0]).cpu(),(mesh.pos[:,1]+out_mesh[0][:,1]).cpu(),tris)

    if was_training:
        pl_module.train()
    return fig

"""Masked autoencoder over mesh patch tokens, with all its building blocks.

This file contains the full MeshMAE stack:

* `MeshPatchBatch` - the flat/ragged input contract, plus `vertex_token_index`
  and `fourier_encode` helpers.
* `PatchEmbed` - local GINE message passing pooled to one token per patch.
* `Attention` / `Block` / `MeshEncoder` - the scalable transformer with
  windowed attention and periodic global blocks.
* `MeshMAE` - Point-MAE-style recipe: mask a high ratio of patch tokens,
  encode only the visible ones, and reconstruct per-vertex fields and local
  geometry of the masked patches with a shallow decoder. `encode()` exposes
  the unmasked encoder for downstream surrogate fine-tuning.
"""


import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GINEConv
from torch_geometric.utils import scatter, to_dense_batch


# --------------------------------------------------------------------------- #
# Input contract and helpers
# --------------------------------------------------------------------------- #
@dataclass
class MeshPatchBatch:
    """A batch of pre-patched mesh crops.

    Patches are assumed spatially compact and ordered along a space-filling
    curve within each crop, so consecutive patch ids are spatial neighbours
    (the encoder's windowed attention relies on this ordering).

    Attributes:
        pos: (N, 3) vertex coordinates, flat across the batch.
        fields: (N, F) normalized simulation fields.
        edge_index: (2, E) intra-patch edges over flat vertex indices.
            Cross-patch edges must be dropped upstream.
        patch: (N,) vertex -> patch id, contiguous over the whole batch.
        patch_batch: (T,) patch -> crop id, non-decreasing.
    """

    pos: Tensor
    fields: Tensor
    edge_index: Tensor
    patch: Tensor
    patch_batch: Tensor

    @property
    def num_patches(self) -> int:
        return self.patch_batch.numel()

    @property
    def num_crops(self) -> int:
        return int(self.patch_batch.max().item()) + 1 if self.patch_batch.numel() else 0


def vertex_token_index(batch: "MeshPatchBatch") -> tuple[Tensor, Tensor, Tensor]:
    """Per-vertex (crop id, dense token position within crop, slot in patch).

    Inverts the flat layout: these index the dense (B, T_max, P_max, ...)
    tensors produced by the reconstruction heads. Requires `patch` sorted.
    """
    num_patches = batch.num_patches
    counts = torch.bincount(batch.patch_batch, minlength=batch.num_crops)
    starts = torch.cumsum(counts, 0) - counts
    v_crop = batch.patch_batch[batch.patch]
    v_pos = batch.patch - starts[v_crop]

    p_counts = torch.bincount(batch.patch, minlength=num_patches)
    p_starts = torch.cumsum(p_counts, 0) - p_counts
    slots = torch.arange(batch.patch.numel(), device=batch.patch.device)
    slots = slots - p_starts[batch.patch]
    return v_crop, v_pos, slots


def fourier_encode(x: Tensor, num_bands: int, max_freq: float = 64.0) -> Tensor:
    """Fourier positional features for coordinates in roughly [-1, 1].

    Returns (..., D * num_bands * 2) for input (..., D).
    """
    freqs = torch.logspace(
        0.0, math.log10(max_freq), num_bands, device=x.device, dtype=x.dtype
    )
    angles = x.unsqueeze(-1) * freqs * math.pi  # (..., D, num_bands)
    feats = torch.cat([angles.sin(), angles.cos()], dim=-1)
    return feats.flatten(-2)


# --------------------------------------------------------------------------- #
# Patch embedding
# --------------------------------------------------------------------------- #
class PatchEmbed(nn.Module):
    """Local GINE message passing within each patch, pooled to one token.

    Per-vertex input is [pos - patch_centroid, fields]; two GINEConv rounds
    over intra-patch edges propagate local geometry, then a masked mean over
    each patch yields the token. A Fourier encoding of the patch centroid is
    added so tokens carry their absolute location.
    """

    def __init__(
        self,
        num_fields: int,
        dim: int,
        num_centroid_bands: int = 8,
        num_conv_layers: int = 2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(3 + num_fields, dim)
        self.edge_proj = nn.Linear(4, dim)  # relative offset + length

        self.convs = nn.ModuleList()
        for _ in range(num_conv_layers):
            mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.convs.append(GINEConv(mlp, train_eps=True))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(num_conv_layers))

        self.centroid_proj = nn.Linear(3 * num_centroid_bands * 2, dim)
        self.num_centroid_bands = num_centroid_bands
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self, batch: MeshPatchBatch
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Returns (tokens, centroids, token_mask, rel_pos).

        tokens: (B, T_max, D) dense patch tokens.
        centroids: (B, T_max, 3) patch centroids (zeros at padding).
        token_mask: (B, T_max) bool, True at real tokens.
        rel_pos: (N, 3) vertex offsets from their patch centroid (flat),
            needed later as the geometry reconstruction target.
        """
        num_patches = batch.num_patches
        centroids = scatter(
            batch.pos, batch.patch, dim=0, dim_size=num_patches, reduce="mean"
        )
        rel_pos = batch.pos - centroids[batch.patch]

        x = self.input_proj(torch.cat([rel_pos, batch.fields], dim=-1))

        src, dst = batch.edge_index
        offset = batch.pos[dst] - batch.pos[src]
        edge_attr = self.edge_proj(
            torch.cat([offset, offset.norm(dim=-1, keepdim=True)], dim=-1)
        )
        for conv, norm in zip(self.convs, self.norms):
            x = x + conv(norm(x), batch.edge_index, edge_attr)

        tokens = scatter(x, batch.patch, dim=0, dim_size=num_patches, reduce="mean")
        tokens = tokens + self.centroid_proj(
            fourier_encode(centroids, self.num_centroid_bands)
        )
        tokens = self.out_norm(tokens)

        dense_tokens, token_mask = to_dense_batch(tokens, batch.patch_batch)
        dense_centroids, _ = to_dense_batch(centroids, batch.patch_batch)
        return dense_tokens, dense_centroids, token_mask, rel_pos


# --------------------------------------------------------------------------- #
# Scalable transformer encoder
# --------------------------------------------------------------------------- #
class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, keep: Tensor | None = None) -> Tensor:
        """x: (B, L, D); keep: (B, L) bool, False at padding."""
        b, l, d = x.shape
        qkv = self.qkv(x).reshape(b, l, 3, self.num_heads, d // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # (B, H, L, hd)

        attn_mask = None
        if keep is not None:
            # Padding rows would attend to zero keys and produce NaNs; let
            # every position see itself, outputs at padding are discarded.
            attn_mask = keep[:, None, None, :] | torch.eye(
                l, dtype=torch.bool, device=x.device
            )
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).reshape(b, l, d))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, x: Tensor, keep: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.norm1(x), keep)
        return x + self.mlp(self.norm2(x))


def _windowed(block: Block, x: Tensor, keep: Tensor, window: int) -> Tensor:
    b, t, d = x.shape
    pad = (window - t % window) % window
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        keep = F.pad(keep, (0, pad))
    xw = x.view(b * (x.shape[1] // window), window, d)
    kw = keep.view(xw.shape[0], window)
    xw = block(xw, kw)
    x = xw.view(b, -1, d)
    return x[:, :t] if pad else x


class MeshEncoder(nn.Module):
    """Pre-norm transformer with windowed attention and periodic global blocks."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window: int = 256,
        global_every: int = 3,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.window = window
        self.blocks = nn.ModuleList(
            Block(dim, num_heads, mlp_ratio) for _ in range(depth)
        )
        self.is_global = [
            global_every > 0 and (i + 1) % global_every == 0 for i in range(depth)
        ]
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        """x: (B, T, D) tokens; keep: (B, T) bool, False at padding."""
        for block, is_global in zip(self.blocks, self.is_global):
            if is_global or x.shape[1] <= self.window:
                x = block(x, keep)
            else:
                x = _windowed(block, x, keep, self.window)
        return self.norm(x)


# --------------------------------------------------------------------------- #
# Masked autoencoder
# --------------------------------------------------------------------------- #
class MeshMAE(nn.Module):
    def __init__(
        self,
        num_fields: int,
        dim: int = 384,
        depth: int = 8,
        num_heads: int = 6,
        window: int = 256,
        global_every: int = 3,
        dec_dim: int = 192,
        dec_depth: int = 4,
        dec_num_heads: int = 6,
        mask_ratio: float = 0.75,
        # Upper bound on vertices per patch; reconstruction heads emit this
        # many slots per token. Vertices beyond it are ignored in the loss.
        patch_size_max: int = 96,
        lambda_geom: float = 1.0,
        num_centroid_bands: int = 8,
        # GraphMAE-style scaled cosine error for the field loss instead of MSE.
        use_sce: bool = False,
        sce_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_fields = num_fields
        self.dim = dim
        self.depth = depth
        self.num_heads = num_heads
        self.window = window
        self.global_every = global_every
        self.dec_dim = dec_dim
        self.dec_depth = dec_depth
        self.dec_num_heads = dec_num_heads
        self.mask_ratio = mask_ratio
        self.patch_size_max = patch_size_max
        self.lambda_geom = lambda_geom
        self.num_centroid_bands = num_centroid_bands
        self.use_sce = use_sce
        self.sce_gamma = sce_gamma

        self.patch_embed = PatchEmbed(num_fields, dim, num_centroid_bands)
        self.encoder = MeshEncoder(dim, depth, num_heads, window, global_every)

        self.enc_to_dec = nn.Linear(dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(dec_dim))
        self.dec_pe = nn.Linear(3 * num_centroid_bands * 2, dec_dim)
        self.dec_blocks = nn.ModuleList(
            Block(dec_dim, dec_num_heads) for _ in range(dec_depth)
        )
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.field_head = nn.Linear(dec_dim, patch_size_max * num_fields)
        self.geom_head = nn.Linear(dec_dim, patch_size_max * 3)
        nn.init.normal_(self.mask_token, std=0.02)

    def _random_token_mask(
        self, token_mask: Tensor, generator: torch.Generator | None = None
    ) -> Tensor:
        """(B, T) bool: True = masked. Only valid tokens are ever masked;
        each crop keeps at least one visible token."""
        noise = torch.rand(token_mask.shape, device=token_mask.device, generator=generator)
        noise[~token_mask] = 2.0  # padding sorts last, never counted as masked
        rank = noise.argsort(dim=1).argsort(dim=1)
        num_valid = token_mask.sum(dim=1, keepdim=True)
        num_keep = (num_valid.float() * (1.0 - self.mask_ratio)).round().clamp(min=1)
        return (rank >= num_keep) & token_mask

    def encode(
        self, batch: MeshPatchBatch
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Full (unmasked) encoding for downstream use.

        Returns tokens (B, T, D), centroids (B, T, 3), token_mask (B, T).
        """
        tokens, centroids, token_mask, _ = self.patch_embed(batch)
        return self.encoder(tokens, token_mask), centroids, token_mask

    def forward(
        self, batch: MeshPatchBatch, generator: torch.Generator | None = None
    ) -> dict[str, Tensor]:
        tokens, centroids, token_mask, rel_pos = self.patch_embed(batch)
        b, t, _ = tokens.shape

        masked = self._random_token_mask(token_mask, generator)
        visible = token_mask & ~masked

        # Pack visible tokens to the front so the encoder only sees them.
        # Sort key pushes masked and padding tokens last while preserving
        # the space-filling-curve order among visible tokens (windowed
        # attention stays spatially meaningful).
        order = torch.argsort(
            (~visible).long() * t + torch.arange(t, device=tokens.device), dim=1
        )
        k_max = int(visible.sum(dim=1).max().item())
        vis_idx = order[:, :k_max]
        vis_tokens = tokens.gather(1, vis_idx[..., None].expand(-1, -1, self.dim))
        vis_keep = visible.gather(1, vis_idx)

        encoded = self.encoder(vis_tokens, vis_keep)

        # Decoder sequence: mask token everywhere, encoded tokens scattered
        # back to their original positions, centroid PE added to all.
        dec = self.mask_token.expand(b, t, self.dec_dim).clone()
        # Crops with fewer visible tokens than k_max have padding slots in
        # vis_idx pointing at masked positions; keep the mask token there.
        dec_src = torch.where(
            vis_keep[..., None], self.enc_to_dec(encoded), self.mask_token
        )
        dec.scatter_(1, vis_idx[..., None].expand(-1, -1, self.dec_dim), dec_src)
        dec = dec + self.dec_pe(fourier_encode(centroids, self.num_centroid_bands))
        for block in self.dec_blocks:
            dec = block(dec, token_mask)
        dec = self.dec_norm(dec)

        pred_fields = self.field_head(dec).view(
            b, t, self.patch_size_max, self.num_fields
        )
        pred_geom = self.geom_head(dec).view(b, t, self.patch_size_max, 3)

        # Per-vertex loss on masked patches only.
        v_crop, v_pos, slots = vertex_token_index(batch)
        v_masked = masked[v_crop, v_pos] & (slots < self.patch_size_max)

        vb, vt, vs = v_crop[v_masked], v_pos[v_masked], slots[v_masked]
        pf = pred_fields[vb, vt, vs]
        pg = pred_geom[vb, vt, vs]
        tf = batch.fields[v_masked]
        tg = rel_pos[v_masked]

        if self.use_sce:
            cos = F.cosine_similarity(pf, tf, dim=-1)
            loss_fields = ((1.0 - cos) ** self.sce_gamma).mean()
        else:
            loss_fields = F.mse_loss(pf, tf)
        loss_geom = F.mse_loss(pg, tg)
        loss = loss_fields + self.lambda_geom * loss_geom

        return {
            "loss": loss,
            "loss_fields": loss_fields,
            "loss_geom": loss_geom,
            "pred_fields": pred_fields,
            "pred_geom": pred_geom,
            "mask": masked,
        }
import h5py
class LitMeshMAE(L.LightningModule):
    def __init__(
        self, lr=1e-3, max_steps=2000, mask_ratio=0.5, n_eval_masks=20
    ):
        super().__init__()
        
        f = h5py.File(args.DATA_H5)
        faces = torch.Tensor(f['faces'][()])
        points = torch.Tensor(f['points'][()])
        self.faces = faces
        self.faces_orig = np.copy(faces)
        self.points = points
        mesh = FixedMesh.from_faces(points,faces)
        self.mesh = mesh
        self.model = MeshMAE(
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
            lambda_geom=1.0,
        )

        self.lr = lr
        self.max_steps_ = max_steps
        self.n_eval_masks = n_eval_masks

    def on_fit_start(self):
        # FixedMesh is a plain dataclass, not module state, so move it once.
        self.mesh = self.mesh.to(self.device)

    def training_step(self, rows, _):
        out = self.model(self.mesh.batch(rows))
        self.log("train_loss", out["loss"], prog_bar=True)
        return out["loss"]

    def validation_step(self, rows, _):
        # Average masked-MSE over several fixed masks for a stable held-out
        # number; ~1.0 is the mean-predictor baseline.
        batch = self.mesh.batch(rows)
        losses = [
            self.model(
                batch, generator=torch.Generator(device=self.device).manual_seed(s)
            )["loss"]
            for s in range(self.n_eval_masks)
        ]
        self.log("val_masked_mse", torch.stack(losses).mean(), prog_bar=True)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_steps_)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step"},
        }

class LitMeshPred(L.LightningModule):
    def __init__(
        self, lr=1e-3, max_steps=2000, mask_ratio=0.5, n_eval_masks=20
    ):
        super().__init__()
        f = h5py.File(args.DATA_H5)
        faces = torch.Tensor(f['faces'][()])
        points = torch.Tensor(f['points'][()])
        self.faces = faces
        self.faces_orig = np.copy(faces)
        self.points = points
        mesh = FixedMesh.from_faces(points,faces)
        self.mesh = mesh
        self.model = MeshMAE(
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
            lambda_geom=1.0,
        )
        self.head = EncoderFieldHead(self.model,2)

        self.lr = lr
        self.max_steps_ = max_steps
        self.n_eval_masks = n_eval_masks

    def on_fit_start(self):
        self.mesh = self.mesh.to(self.device)

    def training_step(self, rows, _):
        out = self.head(self.mesh.batch(rows))
        out = out.view(rows[1].shape[0], self.mesh.num_nodes, -1)
        out = self.mesh.restore(out.transpose(0, 1)).transpose(0, 1)
        loss = F.mse_loss(out,rows[1])
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, rows, _):
        out = self.head(self.mesh.batch(rows))
        out = out.view(rows[1].shape[0], self.mesh.num_nodes, -1)
        out = self.mesh.restore(out.transpose(0, 1)).transpose(0, 1)
        loss = F.mse_loss(out,rows[1])
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_steps_)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step"},
        }


class EncoderFieldHead(nn.Module):
    """Per-vertex MLP head fed by [patch token, Fourier(rel_pos), fields].

    The wrapped MAE is held by reference (and registered as a submodule, so
    checkpoints of this model contain the full MAE); unfrozen finetuning
    updates it in place -- deep-copy first to keep the pretrained checkpoint
    pristine. Input fields must match the pretraining contract (same count
    and normalization). The MAE decoder rides along unused: build optimizers
    from `head_parameters()` and `encoder_parameters()` rather than
    `parameters()`.

    Set `use_input_fields=False` when the targets overlap the input fields
    and the skip connection into the head would shortcut the task (e.g.
    field completion / denoising).
    """

    def __init__(
        self,
        mae: MeshMAE,
        num_out_fields: int,
        head_hidden: int = 256,
        num_rel_pos_bands: int = 8,
        use_input_fields: bool = True,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.mae = mae
        self.num_rel_pos_bands = num_rel_pos_bands
        self.use_input_fields = use_input_fields

        head_in = mae.dim + 3 * num_rel_pos_bands * 2
        if use_input_fields:
            head_in += mae.num_fields
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, num_out_fields),
        )
        if freeze_encoder:
            self.set_encoder_frozen(True)

    def encoder_parameters(self) -> Iterator[nn.Parameter]:
        """Pretrained parameters this model actually uses (patch_embed +
        encoder; the MAE decoder is excluded)."""
        yield from self.mae.patch_embed.parameters()
        yield from self.mae.encoder.parameters()

    def head_parameters(self) -> Iterator[nn.Parameter]:
        return self.head.parameters()

    def set_encoder_frozen(self, frozen: bool = True) -> None:
        for p in self.encoder_parameters():
            p.requires_grad_(not frozen)

    def forward(self, batch: MeshPatchBatch) -> Tensor:
        """Returns per-vertex predictions, flat (N, num_out_fields)."""
        tokens, centroids, token_mask = self.mae.encode(batch)

        # to_dense_batch preserves patch order within each crop and
        # patch_batch is non-decreasing, so masking out padding recovers
        # flat (T_total, ...) tensors aligned with patch ids.
        tokens_flat = tokens[token_mask]
        centroids_flat = centroids[token_mask]
        rel_pos = batch.pos - centroids_flat[batch.patch]

        parts = [
            tokens_flat[batch.patch],
            fourier_encode(rel_pos, self.num_rel_pos_bands),
        ]
        if self.use_input_fields:
            parts.append(batch.fields)
        return self.head(torch.cat(parts, dim=-1))


def faces_to_edges(faces: Tensor) -> Tensor:
    """Element connectivity -> undirected mesh edge_index (2, E).

    `faces` is (num_elements, k): k=3 for triangles, 4 for tets, etc. Every
    unordered pair of nodes within an element becomes an edge; edges shared
    between elements are deduplicated. Both directions are returned.
    """
    k = faces.shape[1]
    pairs = torch.combinations(torch.arange(k, device=faces.device), 2)
    e = faces[:, pairs].reshape(-1, 2).T  # (2, num_elements * C(k,2))
    e = torch.sort(e, dim=0).values  # canonical orientation for dedup
    e = torch.unique(e, dim=1)
    return torch.cat([e, e.flip(0)], dim=1)


def morton_order(pos: Tensor, bits: int = 21) -> Tensor:
    """Z-order (Morton) sort of 3D points; returns the permutation indices.

    A cheap stand-in for a Hilbert curve: consecutive indices in the returned
    order are spatially close, which is what the encoder's windowed attention
    and the contiguous-run patching rely on.
    """
    p = pos - pos.min(0).values
    p = p / (p.max() + 1e-9)
    q = (p * ((1 << bits) - 1)).long()
    key = torch.zeros(len(pos), dtype=torch.long, device=pos.device)
    for b in range(bits):
        for d in range(3):
            key |= ((q[:, d] >> b) & 1) << (3 * b + d)
    return key.argsort()

def hilbert_order(pos: Tensor, bits: int = 16) -> Tensor:
    """Hilbert-curve sort of points; returns the permutation indices.

    Unlike Morton/Z-order, the Hilbert curve has no large jumps: consecutive
    points are always spatial neighbours, so patches (contiguous runs) are
    compact. This both reduces overlap of patch bounding boxes in plots and
    improves the spatial locality of the encoder's windowed attention. Uses
    Skilling's transpose algorithm, valid for any dimension; positions are
    quantized to `bits` per axis.
    """
    n = pos.shape[1]
    p = pos - pos.min(0).values
    p = p / (p.max() + 1e-9)
    X = (p * ((1 << bits) - 1)).long()  # (N, n) in [0, 2^bits)

    # Skilling AxesToTranspose (geometric axes -> Hilbert transpose).
    M = 1 << (bits - 1)
    q = M
    while q > 1:
        p_ = q - 1
        for i in range(n):
            cond = (X[:, i] & q) != 0
            if i == 0:
                X[:, 0] = torch.where(cond, X[:, 0] ^ p_, X[:, 0])
            else:
                x0, xi = X[:, 0].clone(), X[:, i].clone()
                t = (x0 ^ xi) & p_
                X[:, 0] = torch.where(cond, x0 ^ p_, x0 ^ t)
                X[:, i] = torch.where(cond, xi, xi ^ t)
        q >>= 1
    for i in range(1, n):
        X[:, i] ^= X[:, i - 1].clone()
    t = torch.zeros_like(X[:, 0])
    q = M
    while q > 1:
        t = torch.where((X[:, n - 1] & q) != 0, t ^ (q - 1), t)
        q >>= 1
    for i in range(n):
        X[:, i] ^= t

    # Interleave the transpose into a scalar key (axis 0 most significant).
    key = torch.zeros(X.shape[0], dtype=torch.long, device=pos.device)
    for b in reversed(range(bits)):
        for i in range(n):
            key = (key << 1) | ((X[:, i] >> b) & 1)
    return key.argsort()

@dataclass
class FixedMesh:
    """Preprocessed static structure for one mesh shared across samples.

    Node order here is the Morton order, not the caller's original order;
    use `reorder_fields` to align field tensors and `restore` to map
    per-node predictions back to the original numbering.
    """

    pos: Tensor  # (N, 3), Morton-ordered, normalized to [-1, 1]
    edge_index: Tensor  # (2, E) intra-patch edges, Morton-indexed
    patch: Tensor  # (N,) node -> patch id, contiguous runs
    order: Tensor  # (N,) original index of each Morton-ordered node
    patch_size: int

    @classmethod
    def from_faces(
        cls,
        pos: Tensor,
        faces: Tensor,
        patch_size: int = 32,
        one_indexed: bool = False,
    ) -> "FixedMesh":
        """Build from node positions and element connectivity.

        `pos` is (num_nodes, 3), or (num_nodes, 2) for a planar mesh (embedded
        at z=0). `faces` is (num_elements, k). Set `one_indexed=True` for FE
        formats (Exodus, Abaqus, Gmsh) that number nodes from 1.
        """
        pos = pos.float()
        faces = faces.long()
        if one_indexed:
            faces = faces - 1

        if pos.ndim != 2 or pos.shape[1] not in (2, 3):
            hint = ""
            if pos.ndim == 2 and pos.shape[0] in (2, 3):
                hint = f" — looks transposed; try pos.T of shape {tuple(pos.shape[::-1])}"
            raise ValueError(
                "pos must be (num_nodes, 3), or (num_nodes, 2) for a planar "
                f"mesh; got {tuple(pos.shape)}{hint}"
            )
        if pos.shape[1] == 2:  # planar mesh: embed in 3D at z=0
            pos = torch.cat([pos, pos.new_zeros(len(pos), 1)], dim=1)

        if faces.ndim != 2 or faces.shape[1] < 2:
            raise ValueError(
                f"faces must be (num_elements, k>=2); got {tuple(faces.shape)}"
            )
        n, fmax = len(pos), int(faces.max())
        if fmax >= n:
            hint = ""
            if not one_indexed and fmax == n and int(faces.min()) == 1:
                hint = " — faces look 1-indexed; pass one_indexed=True"
            raise ValueError(
                f"faces reference node id {fmax} but pos has only {n} nodes"
                f"{hint}"
            )

        order = hilbert_order(pos)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(len(pos), device=pos.device)

        pos = pos[order]
        lo, hi = pos.min(0).values, pos.max(0).values
        pos = 2 * (pos - lo) / (hi - lo + 1e-9) - 1

        edge_index = inv[faces_to_edges(faces)]  # remap to Morton indices
        patch = torch.arange(len(pos), device=pos.device) // patch_size
        keep = patch[edge_index[0]] == patch[edge_index[1]]  # drop cross-patch
        return cls(pos, edge_index[:, keep], patch, order, patch_size)

    @property
    def num_nodes(self) -> int:
        return self.pos.shape[0]

    @property
    def num_patches(self) -> int:
        return int(self.patch.max().item()) + 1

    def to(self, device) -> "FixedMesh":
        return FixedMesh(
            self.pos.to(device),
            self.edge_index.to(device),
            self.patch.to(device),
            self.order.to(device),
            self.patch_size,
        )

    def reorder_fields(self, fields: Tensor, node_axis: int = -2) -> Tensor:
        """Permute a field tensor onto the mesh's node order. For data shaped
        (num_samples, N, F) the node axis is -2 (the default)."""
        return torch.index_select(fields, node_axis, self.order.to(fields.device))

    def restore(self, values: Tensor) -> Tensor:
        """Inverse of the node permutation: map per-node values (N, ...) in
        mesh order back to the caller's original node numbering."""
        out = torch.empty_like(values)
        out[self.order.to(values.device)] = values
        return out

    def remap_faces(self, faces: Tensor) -> Tensor:
        """Remap element/triangle connectivity from the caller's ORIGINAL node
        ids to this mesh's node order. Required before plotting connectivity
        against `pos` or batch tensors, which are in mesh order — passing raw
        faces instead produces a scrambled-looking field."""
        inv = torch.empty_like(self.order)
        inv[self.order] = torch.arange(self.num_nodes, device=self.order.device)
        return inv.to(faces.device)[faces.long()]

    def batch(self, rows: Tensor) -> MeshPatchBatch:
        """Assemble a MeshPatchBatch from a field slice in the caller's
        ORIGINAL node order, shaped (B, N) or (B, N, F).

        Fields are reordered onto the mesh's node order internally, so callers
        never need to apply `reorder_fields` themselves (normalize beforehand).
        Predictions come back in mesh order; use `restore` to map them back.
        """
        rows = rows[0]
        if rows.dim() == 2:
            rows = rows.unsqueeze(-1)
        
        rows = self.reorder_fields(rows, node_axis=1)
        b, n = rows.shape[0], self.num_nodes
        t = self.num_patches
        ar = torch.arange(b, device=self.pos.device)
        return MeshPatchBatch(
            pos=self.pos.repeat(b, 1),
            fields=rows.reshape(b * n, rows.shape[-1]),
            edge_index=torch.cat(
                [self.edge_index + i * n for i in range(b)], dim=1
            ),
            patch=torch.cat([self.patch + i * t for i in range(b)]),
            patch_batch=torch.repeat_interleave(ar, t),
        )

def cli_main():
    _ = LightningCLI(save_config_kwargs={"overwrite": True})

if __name__ == "__main__":
    cli_main()
