import torch
from lightning.pytorch.callbacks import Callback


class FreezeBackbone(Callback):
    """Freeze backbone weights after checkpoint is loaded, allowing only task heads to train."""

    # TODO: recouncil this with that in callbacks/__init__.py
    def on_fit_start(self, trainer, pl_module):
        pl_module.backbone.freeze()


class BackboneWeightSanityCheck(Callback):
    """
    Snapshot 10 backbone scalar weights before training; compare after to verify they didn't move.

    This is moreso a sanity check for me rather than something useful.
    """

    def on_train_start(self, trainer, pl_module):
        params = list(pl_module.backbone.parameters())
        flat = torch.cat([p.detach().cpu().flatten() for p in params])
        idx = torch.randperm(len(flat))[:10]
        self._snapshot = flat[idx].clone()
        self._idx = idx
        print(f"[BackboneWeightSanityCheck] Snapshot: {self._snapshot.tolist()}")

    def on_train_end(self, trainer, pl_module):
        params = list(pl_module.backbone.parameters())
        flat = torch.cat([p.detach().cpu().flatten() for p in params])
        after = flat[self._idx]
        delta = (after - self._snapshot).abs().max().item()
        print(f"[BackboneWeightSanityCheck] After:    {after.tolist()}")
        print(
            f"[BackboneWeightSanityCheck] Max abs delta: {delta:.2e} ({'FROZEN' if delta < 1e-9 else 'MOVED — check optimizer!'})"
        )
