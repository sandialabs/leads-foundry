# run_sweep_checkpoint_finetunes.py
# Finetune from every intermediate checkpoint of a single pretrain run,
# modeled after run_sweep_pretrain_ablations.py.
#
# The pretrain run is assumed to already exist and to have saved
# `step-step=<N>.ckpt` files every CKPT_INTERVAL steps. Every finetune job is
# independent, so workers (one per GPU) just drain a static queue.

import queue
import re
import subprocess
import tempfile
import threading
from pathlib import Path

import yaml

GPUS = [0, 1, 2, 3]

PRETRAIN_RUN_NAME = "pretrain_1000"
PRETRAIN_LOG_DIR = Path("logs/steady_state")
CKPT_DIR = PRETRAIN_LOG_DIR / PRETRAIN_RUN_NAME / "checkpoints"

# Set to a list of ints (e.g. [100_000, 500_000, 1_000_000]) to hardcode;
# None discovers every `step-step=*.ckpt` in CKPT_DIR (last.ckpt is skipped).
CHECKPOINT_STEPS = None

FINETUNE_SIZES = [(1, None), (100, None)]  # (max_shards, train_samples)
SEEDS = [42]
FINETUNE_STEPS = 20_000

EXPERIMENT = "ckpt_ablation"

_CKPT_RE = re.compile(r"step-step=(\d+)\.ckpt$")


def discover_checkpoint_steps():
    steps = []
    for p in CKPT_DIR.glob("step-step=*.ckpt"):
        m = _CKPT_RE.search(p.name)
        if m:
            steps.append(int(m.group(1)))
    if not steps:
        raise FileNotFoundError(f"No step checkpoints found in {CKPT_DIR}")
    return sorted(steps)


def run_checkpoint_finetuning(
    ckpt_step, shards, train_samples, max_steps, seed=42, device=None
):
    with open("steady_state_finetune.yaml") as f:
        config = yaml.safe_load(f)

    run_name = f"finetune_{shards}"
    if train_samples:
        run_name += f"_{train_samples}"
    run_name += f"_pretrained_{PRETRAIN_RUN_NAME}_step{ckpt_step}_seed{seed}"

    config["data"]["init_args"]["max_shards"] = shards
    if train_samples:
        config["data"]["init_args"]["max_train_samples"] = train_samples
    config["trainer"]["logger"][0]["init_args"]["version"] = run_name
    config["trainer"]["logger"][1]["init_args"]["run_name"] = run_name
    config["trainer"]["val_check_interval"] = 500
    config["trainer"]["logger"][1]["init_args"]["experiment_name"] = EXPERIMENT
    if device is not None:
        config["trainer"]["devices"] = [device]

    # Point at the requested intermediate checkpoint
    ckpt_path = CKPT_DIR / f"step-step={ckpt_step}.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    config["trainer"]["callbacks"][2]["init_args"]["path"] = str(ckpt_path)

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
    import mlflow

    mlflow.set_tracking_uri("./mlruns")  # must match tracking_uri in the yaml
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT)

    ckpt_steps = CHECKPOINT_STEPS or discover_checkpoint_steps()
    print(f"Checkpoint steps: {ckpt_steps}")

    jobs = queue.Queue()
    lock = threading.Lock()
    failures = []

    # Enqueue by checkpoint step (outer) so early/late checkpoints are
    # spread across workers roughly evenly.
    for ckpt_step in ckpt_steps:
        for shards, train_samples in FINETUNE_SIZES:
            for seed in SEEDS:
                jobs.put(
                    (
                        f"finetune_{shards}_{train_samples}"
                        f"_{PRETRAIN_RUN_NAME}_step{ckpt_step}_seed{seed}",
                        dict(
                            ckpt_step=ckpt_step,
                            shards=shards,
                            train_samples=train_samples,
                            max_steps=FINETUNE_STEPS,
                            seed=seed,
                        ),
                    )
                )

    print(f"{jobs.qsize()} finetune jobs on {len(GPUS)} GPUs")

    def worker(gpu):
        while True:
            try:
                name, kwargs = jobs.get_nowait()
            except queue.Empty:
                return
            print(f"\n{'=' * 50}")
            print(f"[gpu {gpu}] {name}")
            print(f"{'=' * 50}\n")
            try:
                run_checkpoint_finetuning(device=gpu, **kwargs)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                print(f"[gpu {gpu}] FAILED: {name} ({e})")
                with lock:
                    failures.append(name)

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
