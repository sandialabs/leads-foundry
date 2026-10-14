# LLRD as a Lightning Callback. Note: must input depth! The current implementation
# might fail for different models.
#
# Example
#
#   callbacks:
#     ...
#     - class_path: leads_foundry.callbacks.llrd.LLRDCallback
#       init_args:
#         layer_decay: 0.75
#
# Reads base lr / weight_decay from the optimizer built by the yaml-level
# `optimizer:` block (which stays as-is), then rebuilds its param_groups with
# lr = base_lr * layer_decay**(depth+1-layer_id). Safe at on_fit_start because
# AdamW state is still empty. layer_decay=None -> no-op (uniform lr).

from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import MLFlowLogger


class LLRDCallback(Callback):
    def __init__(self, layer_decay: float | None = 0.75, depth: int = 12):
        self.layer_decay = layer_decay
        self.depth = depth

    def _layer_id(self, name: str) -> int:
        # 0 = embeddings, i+1 = block i, depth+1 = head / final norm / rest
        if name.startswith("backbone.blocks."):
            return int(name.split(".")[2]) + 1
        if name.startswith(
            (
                "backbone.patch_embed",
                "backbone.pos_embed",
                "backbone.register_tokens",
                "backbone.cls_token",
            )
        ):
            return 0
        return self.depth + 1

    def on_fit_start(self, trainer, pl_module):
        opt = trainer.optimizers[0]

        if self.layer_decay is not None:
            base_lr = opt.defaults["lr"]
            base_wd = opt.defaults["weight_decay"]

            groups = {}
            for name, p in pl_module.named_parameters():
                if not p.requires_grad:
                    continue

                lid = self._layer_id(name)

                # no wd on 1-d params (biases, norms) or embeddings
                # I believe this is what some model does; it passes smell check.
                wd = (
                    0.0
                    if (p.ndim <= 1 or "pos_embed" in name or "register_tokens" in name)
                    else base_wd
                )

                g = groups.setdefault(
                    (lid, wd),
                    {
                        "lr": base_lr * self.layer_decay ** (self.depth + 1 - lid),
                        "weight_decay": wd,
                        "params": [],
                    },
                )
                g["params"].append(p)

            opt.param_groups.clear()
            for g in groups.values():
                opt.add_param_group(g)  # fills in betas etc. from defaults

        # sanity check: print + log per-group (lr, wd, n_params)
        summary = sorted(
            (g["lr"], g["weight_decay"], len(g["params"])) for g in opt.param_groups
        )

        print("optimizer param groups (lr, wd, n_params):")
        for lr, wd, n in summary:
            print(f"  lr={lr:.3e}  wd={wd}  n={n}")

        lrs = [g["lr"] for g in opt.param_groups]
        for logger in trainer.loggers:
            if isinstance(logger, MLFlowLogger):
                logger.log_hyperparams(
                    {
                        "opt_layer_decay": self.layer_decay,
                        "opt_num_groups": len(opt.param_groups),
                        "opt_lr_head": max(lrs),
                        "opt_lr_bottom": min(lrs),
                        "opt_groups": str(
                            [(f"{lr:.1e}", wd, n) for lr, wd, n in summary]
                        )[:480],
                    }
                )
