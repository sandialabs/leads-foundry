# run_sweep_pretrain_ablations.py
# Backbone ablation sweep, modeled after run_sweep_pretrain_parallel.py.
# Sweeps over mask and patch sizes.

import queue
import subprocess
import tempfile
import threading
from pathlib import Path
import torch
import yaml
import os

# Choice of GPUs to populate
GPUS = [1, 2, 3, 4, 5, 6]

MASK_RATIOS = [10, 30, 50, 70, 90]  # percent
# PATCH_SIZES = [4, 8, 16, 32] # 2 is generally way too much
PATCH_SIZES = [4]
PRETRAIN_SHARDS = 1000
FINETUNE_SIZES = [(1, 64), (1, None), (100, None)]  # (max_shards, train_samples)

SEED = 42
PRETRAIN_STEPS = 150_000
FINETUNE_STEPS = 20_000
CKPT_EVERY = 50_000  # must divide PRETRAIN_STEPS so the final step is saved; kinda dumb; should look into more robust
assert PRETRAIN_STEPS % CKPT_EVERY == 0  # CHANGED (new)

EXPERIMENT = "mr_ps_ablation"
LOG_ROOT = Path("logs/steady_state")  # CHANGED (new): was hardcoded in several places


# micro-batches per optimizer step, by patch size; global batch stays 64
GRAD_ACCUM = {4: 2}


def set_devices(config, device, patch_size):
    if device is not None:
        config["trainer"]["devices"] = [device]
    accum = GRAD_ACCUM.get(patch_size, 1)
    if accum > 1:
        bs = config["data"]["init_args"]["batch_size"]
        assert bs % accum == 0, (bs, accum)
        config["data"]["init_args"]["batch_size"] = bs // accum
        config["trainer"]["accumulate_grad_batches"] = accum


def subprocess_env(master_port):
    env = dict(os.environ)
    if master_port is not None:
        env["MASTER_PORT"] = str(master_port)
    return env


# I don't want to rerun the same finetuning
def ckpt_finished(run_dir, expected_steps):
    """True iff run_dir/checkpoints/last.ckpt exists and reached expected_steps."""
    ckpt = Path(run_dir) / "checkpoints" / "last.ckpt"
    if not ckpt.exists():
        return False
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    return state.get("global_step", 0) >= expected_steps


# >>> CHANGED (new): single source of truth for run names, used by both the
# run functions and the skip checks (the old skip check built the finetune name
# separately and would mismatch if train_samples were None).
def pretrain_run_name(mask_pct, patch_size):
    return f"pretrain_{PRETRAIN_SHARDS}_mask{mask_pct}_patch{patch_size}"


def finetune_run_name(mask_pct, patch_size, shards, train_samples, seed):
    name = f"finetune_{shards}"
    if train_samples:
        name += f"_{train_samples}"
    return name + f"_pretrained_mask{mask_pct}_patch{patch_size}_seed{seed}"


def scratch_run_name(patch_size, shards, train_samples, seed):
    name = f"finetune_nopretrained_{shards}"
    if train_samples:
        name += f"_{train_samples}"
    return name + f"_patch{patch_size}_seed{seed}"


def run_ablation_pretraining(
    mask_pct, patch_size, max_steps, device=None, master_port=None
):
    with open("steady_state.yaml") as f:
        config = yaml.safe_load(f)

    run_name = pretrain_run_name(mask_pct, patch_size)  # CHANGED: uses helper

    # >>> CHANGED (new): never touch a backbone that already reached max_steps
    run_dir = LOG_ROOT / run_name
    if ckpt_finished(run_dir, max_steps):
        print(f"{run_name}: already at {max_steps} steps, nothing to do")
        return
    # <<< CHANGED

    config["data"]["init_args"]["max_shards"] = PRETRAIN_SHARDS
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["logger"][1]["init_args"]["experiment_name"] = EXPERIMENT
    # if device is not None:
    #     config["trainer"]["devices"] = [device]
    set_devices(config, device, patch_size)

    assert 0 < mask_pct < 100, "mask_pct is a percentage"
    config["model"]["init_args"]["preprocess"]["init_args"]["mask_ratio"] = (
        mask_pct / 100
    )
    # (MAEPreprocess defaults to no_priority=True: uniform masking, no discards)

    # Patch size must agree between preprocess, backbone, and MAE decoder head
    # (the yaml leaves MAEHead's patch_size at its default of 8, so set it here).
    config["model"]["init_args"]["preprocess"]["init_args"]["patch_size"] = patch_size
    config["model"]["init_args"]["backbone"]["init_args"]["patch_size"] = patch_size
    config["model"]["init_args"]["taskhead"][0]["init_args"]["patch_size"] = patch_size
    # callbacks[1] is MAEVisualizationCallback; keep its patching consistent
    config["trainer"]["callbacks"][1]["init_args"]["patch_size"] = patch_size

    # >>> CHANGED (new): callbacks[0] is the ModelCheckpoint. Save every 50k so
    # step 150k (the final step) actually gets written, along with last.ckpt.
    config["trainer"]["callbacks"][0]["init_args"]["every_n_train_steps"] = CKPT_EVERY
    # <<< CHANGED

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config = f.name

    # >>> CHANGED (new): resume logic.
    # The unfinished last.ckpt (step 100k) is renamed to resume_from.ckpt and we
    # resume from that. Renaming matters: if a last.ckpt already exists in the
    # directory, a fresh ModelCheckpoint writes last-v1.ckpt instead of
    # overwriting it, and everything downstream would keep reading the stale
    # 100k file. If an earlier resume crashed, resume_from.ckpt is still there
    # and gets reused. Optimizer + LR scheduler state are restored, and
    # max_steps is unchanged, so the schedule continues as originally planned.
    ckpt_dir = run_dir / "checkpoints"
    last = ckpt_dir / "last.ckpt"
    resume = ckpt_dir / "resume_from.ckpt"
    if last.exists():
        last.replace(resume)

    cmd = [
        "uv",
        "run",
        "-m",
        "leads_foundry.train_network",
        "fit",
        "--config",
        temp_config,
        "--trainer.max_steps",
        f"{max_steps}",
    ]
    if resume.exists():
        print(f"{run_name}: resuming from {resume}")
        cmd += ["--ckpt_path", str(resume)]
    else:
        print(f"{run_name}: no checkpoint found, training from scratch")
    # <<< CHANGED

    try:
        subprocess.run(cmd, check=True, env=subprocess_env(master_port))
    finally:
        Path(temp_config).unlink()

    # >>> CHANGED (new): fail loudly if the final checkpoint still isn't there,
    # so the dependent finetunes don't run on a stale backbone.
    if not ckpt_finished(run_dir, max_steps):
        raise subprocess.CalledProcessError(
            1, cmd, f"{run_name}: last.ckpt did not reach {max_steps} steps"
        )
    # <<< CHANGED


def run_ablation_finetuning(
    mask_pct,
    patch_size,
    shards,
    train_samples,
    max_steps,
    seed=42,
    device=None,
    scratch=False,
    master_port=None,
):
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    if scratch:
        run_name = scratch_run_name(patch_size, shards, train_samples, seed)
    else:
        pre_name = pretrain_run_name(mask_pct, patch_size)
        run_name = finetune_run_name(mask_pct, patch_size, shards, train_samples, seed)

    config["trainer"]["val_check_interval"] = 500
    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["logger"][1]["init_args"]["experiment_name"] = EXPERIMENT
    # if device is not None:
    #     config["trainer"]["devices"] = [device]
    set_devices(config, device, patch_size)

    # Backbone must match the pretrained one; head must upsample by patch_size.
    config["model"]["init_args"]["backbone"]["init_args"]["patch_size"] = patch_size
    config["model"]["init_args"]["taskhead"]["init_args"]["upsample_factor"] = (
        patch_size
    )

    # Point at the matching pretrain run's checkpoint
    if scratch:
        config["trainer"]["callbacks"].pop(2)  # no pretrained weights to load
    else:
        config["trainer"]["callbacks"][2]["init_args"]["path"] = str(
            LOG_ROOT / pre_name / "checkpoints" / "last.ckpt"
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
            env=subprocess_env(master_port),
        )
    finally:
        Path(temp_config).unlink()


if __name__ == "__main__":
    import mlflow

    mlflow.set_tracking_uri("./mlruns")  # must match tracking_uri in the yaml
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT)

    jobs = queue.Queue()
    lock = threading.Lock()
    pending = 0  # jobs enqueued but not yet fully completed
    failures = []

    def put_job(name, func, kwargs, on_success=None):
        global pending
        with lock:
            pending += 1
        jobs.put((name, func, kwargs, on_success))

    def make_finetune_enqueuer(mask_pct, patch_size):
        """Enqueue the finetunes that depend on a given pretrain checkpoint."""

        def enqueue():
            for shards, train_samples in FINETUNE_SIZES:
                # >>> CHANGED: the "already done" skip moved in here from the
                # old enqueue-finetunes-directly block
                ft_name = finetune_run_name(
                    mask_pct, patch_size, shards, train_samples, SEED
                )
                if ckpt_finished(LOG_ROOT / ft_name, FINETUNE_STEPS):
                    print(f"SKIP {ft_name}: already done")
                    continue
                # <<< CHANGED
                put_job(
                    ft_name,  # CHANGED: uses helper name
                    run_ablation_finetuning,
                    dict(
                        mask_pct=mask_pct,
                        patch_size=patch_size,
                        shards=shards,
                        train_samples=train_samples,
                        max_steps=FINETUNE_STEPS,
                        seed=SEED,
                    ),
                )

        return enqueue

    for mask_pct in MASK_RATIOS:
        for patch_size in PATCH_SIZES:
            pre_name = pretrain_run_name(mask_pct, patch_size)
            enqueue_finetunes = make_finetune_enqueuer(mask_pct, patch_size)
            if ckpt_finished(LOG_ROOT / pre_name, PRETRAIN_STEPS):
                print(f"{pre_name}: backbone finished, enqueueing finetunes")
                enqueue_finetunes()
            else:
                put_job(
                    pre_name,
                    run_ablation_pretraining,
                    dict(
                        mask_pct=mask_pct,
                        patch_size=patch_size,
                        max_steps=PRETRAIN_STEPS,
                    ),
                    on_success=enqueue_finetunes,
                )

    # for mask_pct in MASK_RATIOS:
    #     for patch_size in PATCH_SIZES:
    #         pre_name = pretrain_run_name(mask_pct, patch_size)
    #         if ckpt_finished(LOG_ROOT / pre_name, PRETRAIN_STEPS):
    #             make_finetune_enqueuer(mask_pct, patch_size)()
    #         else:
    #             print(f"SKIP {pre_name}: backbone not at {PRETRAIN_STEPS}, not finetuning")

    # Scratch baseline
    for patch_size in PATCH_SIZES:
        for shards, train_samples in FINETUNE_SIZES:
            ft_name = scratch_run_name(patch_size, shards, train_samples, SEED)
            if ckpt_finished(LOG_ROOT / ft_name, FINETUNE_STEPS):
                print(f"SKIP {ft_name}: already done")
                continue
            put_job(
                ft_name,
                run_ablation_finetuning,
                dict(
                    mask_pct=None,
                    patch_size=patch_size,
                    shards=shards,
                    train_samples=train_samples,
                    max_steps=FINETUNE_STEPS,
                    seed=SEED,
                    scratch=True,
                ),
            )

    def worker(gpu, master_port):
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
                func(device=gpu, master_port=master_port, **kwargs)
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

    threads = [
        threading.Thread(target=worker, args=(gpu, 29500 + i))
        for i, gpu in enumerate(GPUS)
    ]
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
