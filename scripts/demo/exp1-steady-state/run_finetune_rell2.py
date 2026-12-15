# Rerun the 12 finetune arms with relative-L2 as the training loss.
# Reuses the existing MAE pretrain checkpoints (logs/steady_state/pretrain_*);
# run names get a _rell2 suffix so the original MSE runs are untouched.
# Deliberately no `just cleanexperiment` — that would delete the pretrains.
from run_sweep_pretrain import run_finetuning, run_finetuning_nopretrain


def use_rel_l2(config):
    config["model"]["init_args"]["taskhead"]["init_args"]["loss_type"] = "rel_l2"


if __name__ == "__main__":
    for pretrained in [1, 10, 100]:
        for shards in [1, 10, 100]:
            for seed in [42]:
                print(f"\n{'=' * 50}")
                print(
                    f"Rel-L2 finetuning {shards} with pretrained max_shards={pretrained}"
                )
                print(f"{'=' * 50}\n")
                run_finetuning(
                    shards,
                    pretrained_shards=pretrained,
                    max_steps=15000,
                    seed=seed,
                    run_suffix="_rell2",
                    config_overrides=use_rel_l2,
                )

    for shards in [1, 10, 100]:
        for seed in [42]:
            print(f"\n{'=' * 50}")
            print(f"Rel-L2 finetuning with no pretraining max_shards={shards}")
            print(f"{'=' * 50}\n")
            run_finetuning_nopretrain(
                shards,
                max_steps=15000,
                seed=seed,
                run_suffix="_rell2",
                config_overrides=use_rel_l2,
            )
