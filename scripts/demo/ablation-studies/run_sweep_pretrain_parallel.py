# run_sweep_parallel.py
# Parallel version of sweep running. All 5 pretrains + 5 nopretrain
# finetunes are enqueued up front; each pretrain enqueues its 5 dependent
# finetunes when it finishes. Workers (one per GPU) pull from a shared queue
# and exit once nothing is pending.

# Correspond to Table 1: pretraining samples × finetuning pairs

import queue
import subprocess
import tempfile
import threading
from pathlib import Path

import yaml

# Change to however many GPUs avail on your machine
GPUS = [0]

# Different number of samples
# BIG NOTE: the first number loads the number of shards (containing 1k each), the second
# number restricts the first shard to smaller. (e.g. i was not expecting initially to do
# such a low number). For example, the following does 64, 256, 1k, 10k, ....
SWEEP = list(zip([1, 1, 1, 10, 100], [64, 256, None, None, None]))
SEED = 42


# I know mask_ratio is here, but it is not used in this file.
def run_basic_pretraining(
    shards, max_steps: int = 10, train_samples=None, mask_ratio=None, device=None
):
    with open("steady_state.yaml") as f:
        config = yaml.safe_load(f)

    run_name = f"pretrain_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    if mask_ratio:
        run_name += f"_maskratio{mask_ratio}"

    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
        # config["data"]["init_args"]["drop_last"] = False  # We don't want to drop last!
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    if device is not None:
        config["trainer"]["devices"] = [device]

    if mask_ratio:
        if mask_ratio > 1:
            mask_ratio /= 100
            print(f"Assuming mask ratio forgot to divide by 100: {mask_ratio}%.")
        assert mask_ratio < 1, "Mask ratio not less than 1."
        assert mask_ratio > 0, "Mask ratio cannot be negative."
        config["model"]["init_args"]["preprocess"]["init_args"]["mask_ratio"] = (
            mask_ratio
        )
        # If we're changing the mask ratio in the loop; it's for an ablation so no_discard
        config["model"]["init_args"]["preprocess"]["init_args"]["no_discard"] = True

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        subprocess.run(
            [
                "uv",
                "run",
                "-m",
                "leads_foundry.train_network",
                "fit",
                "--config",
                temp_config,
                "--trainer.max_steps",
                f"{max_steps}",
            ],
            check=True,
        )
    finally:
        Path(temp_config).unlink()


def run_finetuning(
    shards,
    pretrained_shards: int,
    max_steps: int = 3,
    seed: int = 42,
    run_suffix: str = "",
    config_overrides=None,
    train_samples=None,
    pretrained_train_samples=None,
    device=None,
):
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if config_overrides:
        config_overrides(config)

    run_name = f"finetune_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    run_name += f"_pretrained_{pretrained_shards}"
    if pretrained_train_samples:
        run_name += f"_{pretrained_train_samples}"
    run_name += f"_seed{seed}{run_suffix}"

    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
        # config["data"]["init_args"]["drop_last"] = False  # We don't want to drop last...
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    if device is not None:
        config["trainer"]["devices"] = [device]

    # Point at the matching pretrain run's checkpoint
    pretrain_run_name = f"pretrain_{pretrained_shards}"
    if pretrained_train_samples:
        pretrain_run_name += f"_{pretrained_train_samples}"
    config["trainer"]["callbacks"][2]["init_args"]["path"] = (
        f"logs/steady_state/{pretrain_run_name}/checkpoints/last.ckpt"
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        subprocess.run(
            [
                "uv",
                "run",
                "-m",
                "leads_foundry.train_network",
                "fit",
                "--config",
                temp_config,
                "--trainer.max_steps",
                f"{max_steps}",
                "--seed_everything",
                f"{seed}",
            ],
            check=True,
        )
    finally:
        Path(temp_config).unlink()


def run_finetuning_nopretrain(
    shards,
    max_steps: int = 3,
    seed: int = 42,
    run_suffix: str = "",
    config_overrides=None,
    train_samples=None,
    device=None,
):
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if config_overrides:
        config_overrides(config)

    run_name = f"finetune_nopretrained_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    run_name += f"_seed{seed}{run_suffix}"

    config["data"]["init_args"]["max_shards"] = shards
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
        # config["data"]["init_args"]["drop_last"] = False  # We don't want to drop last...
    if device is not None:
        config["trainer"]["devices"] = [device]

    # Don't want to load
    config["trainer"]["callbacks"].pop(2)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    try:
        subprocess.run(
            [
                "uv",
                "run",
                "-m",
                "leads_foundry.train_network",
                "fit",
                "--config",
                temp_config,
                "--trainer.max_steps",
                f"{max_steps}",
                "--seed_everything",
                f"{seed}",
            ],
            check=True,
        )
    finally:
        Path(temp_config).unlink()


if __name__ == "__main__":
    # subprocess.run(["just", "cleanexperiment"])

    jobs = queue.Queue()
    lock = threading.Lock()
    pending = 0  # jobs enqueued but not yet fully completed
    failures = []

    # Number of steps to run; please adapt!!!
    steps_finetune = 50000
    steps_pretrain = 1000000

    def put_job(name, func, kwargs, on_success=None):
        global pending
        with lock:
            pending += 1
        jobs.put((name, func, kwargs, on_success))

    def make_finetune_enqueuer(pretrained_shards, pretrained_train_samples):
        """Enqueue the 5 finetunes that depend on a given pretrain checkpoint."""

        def enqueue():
            for shards, train_samples in SWEEP:
                put_job(
                    f"finetune_{shards}_{train_samples}"
                    f"_pretrained_{pretrained_shards}_{pretrained_train_samples}",
                    run_finetuning,
                    dict(
                        shards=shards,
                        pretrained_shards=pretrained_shards,
                        max_steps=steps_finetune,
                        seed=SEED,
                        train_samples=train_samples,
                        pretrained_train_samples=pretrained_train_samples,
                    ),
                )

        return enqueue

    # --------------------------------------------------------------------------------
    # Change the following to determine what jobs to run
    # --------------------------------------------------------------------------------

    # Pretrains first (longest jobs); each enqueues its dependent finetunes on success
    # can comment out for no pretraining.
    for shards, train_samples in SWEEP:
        put_job(
            f"pretrain_{shards}_{train_samples}",
            run_basic_pretraining,
            dict(shards=shards, max_steps=steps_pretrain, train_samples=train_samples),
            # You can comment out for it to enqueue the finetune, and run it after the pretraining
            # is done.
            # on_success=make_finetune_enqueuer(shards, train_samples),
        )

    # I just want to pretrain a SUPER large one and then finetune later
    pretrained_shards = 1000
    pretrained_train_samples = None

    put_job(
        f"pretrain_{pretrained_shards}_{pretrained_train_samples}",
        run_basic_pretraining,
        dict(
            shards=pretrained_shards,
            max_steps=steps_pretrain,
            train_samples=pretrained_train_samples,
        ),
        on_success=make_finetune_enqueuer(
            pretrained_shards,
            pretrained_train_samples,
        ),
    )
    make_finetune_enqueuer(
        pretrained_shards,
        pretrained_train_samples,
    )()

    # Nopretrain finetunes have no dependency
    for shards, train_samples in SWEEP:
        put_job(
            f"finetune_nopretrained_{shards}_{train_samples}",
            run_finetuning_nopretrain,
            dict(
                shards=shards,
                max_steps=steps_finetune,
                seed=SEED,
                train_samples=train_samples,
            ),
        )

    # --------------------------------------------------------------------------------

    # Don't change this
    def worker(gpu):
        global pending
        while True:
            with lock:
                if pending == 0:
                    return
            try:
                name, func, kwargs, on_success = jobs.get(timeout=10)
            except queue.Empty:
                continue  # jobs may still be added by an in-flight pretrain
            print(f"\n{'=' * 50}")
            print(f"[gpu {gpu}] {name}")
            print(f"{'=' * 50}\n")
            try:
                func(device=gpu, **kwargs)
            except subprocess.CalledProcessError as e:
                print(f"[gpu {gpu}] FAILED: {name} ({e})")
                with lock:
                    failures.append(name)
                if on_success is not None:
                    print(f"[gpu {gpu}] dependent finetunes of {name} will not run")
            else:
                if on_success is not None:
                    on_success()
            finally:
                # Decrement AFTER on_success so pending never hits 0 while
                # dependents are still being enqueued
                with lock:
                    pending -= 1

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(f"\n{'=' * 50}")
    if failures:
        print(f"Sweep finished with {len(failures)} failed runs:")
        for name in failures:
            print(f"  - {name}")
    else:
        print("Sweep finished; all runs succeeded.")
    print(f"{'=' * 50}\n")
