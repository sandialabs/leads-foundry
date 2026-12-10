"""Steady-state graph-MAE experiment grid, modeled on
scripts/demo/ablation-studies (temporal branch).

Phases (run in order; each drains a job queue, one job per GPU):

  pretrain  LitGridMAE on PRETRAIN_SIZES of the training split
  finetune  LitGridPred for every (pretrain size, finetune size, seed), plus
            from-scratch and frozen-encoder baselines
  test      the best (val_rel_l2) checkpoint of every finished finetune run on
            in-distribution val and ood_poly/test

    uv run run_sweep.py --phase all --gpus 0 1 2 3
    uv run run_sweep.py --sweep steady_state_p64_m75 --phase finetune --gpus 0 1 --dry-run

Finished runs leave logs/<SWEEP>/<name>/DONE and are skipped; runs that
were killed resume from their last.ckpt. Just resubmit after a timeout.
"""

import argparse
import os
import queue
import subprocess
import tempfile
import threading
from pathlib import Path

import yaml


import argparse

parser = argparse.ArgumentParser()

parser.add_argument("DATA_DIR")

args = parser.parse_args()

HERE = Path(__file__).resolve().parent
TRACKING_URI = "sqlite:///mlflow.db"  # must match the yamls

DATA_DIR = args.DATA_DIR
OOD_DIR = f"{DATA_DIR}/ood_poly"

# (max_shards, max_train_samples); 1 shard = 1000 samples, train has 100 shards
PRETRAIN_SIZES = [(1, None), (10, None), (100, None)]
FINETUNE_SIZES = [(1, 100), (1, None), (10, None)]
FROZEN_FROM = [(100, None)]  # pretrain sizes to also finetune with a frozen encoder
SEEDS = [42]

# Each sweep gets its own log dir (logs/<name>) and MLflow experiment so DONE
# markers and checkpoints from other sweeps are not reused. Pick one with
# --sweep. Keys:
#   pretrain_sweep  where the pretrain runs live; another sweep's name reuses
#                   its checkpoints (patch_size in the yamls must match)
#   lrs             peak finetune lrs (warmup + cosine, see finetune.yaml)
#   mask_ratio      pretrain MAE mask ratio (default: pretrain.yaml, 0.5)
#   scratch         also run the no-pretraining baselines
# Earlier sweeps, run before this table existed: logs/steady_state (patch 32,
# finetune lr 3e-4 cosine; experiment steady_state_graphmae) and
# logs/steady_state_p64 (patch 64, finetune lr 1e-5 constant).
SWEEPS = {
    "steady_state_p64_lr": dict(
        pretrain_sweep="steady_state_p64", lrs=[1e-4, 3e-4, 1e-3], scratch=True
    ),
    # 75% masking; scratch baselines don't depend on it, so reuse the lr sweep's
    "steady_state_p64_m75": dict(
        pretrain_sweep="steady_state_p64_m75", lrs=[3e-4, 1e-3],
        mask_ratio=0.75, scratch=False,
    ),
}
DEFAULT_SWEEP = "steady_state_p64_lr"


def select_sweep(name):
    global SWEEP, LOG_DIR, PRETRAIN_LOG_DIR, EXPERIMENT, FINETUNE_LRS, MASK_RATIO, SCRATCH
    cfg = SWEEPS[name]
    SWEEP = name
    LOG_DIR = Path("logs") / name
    PRETRAIN_LOG_DIR = Path("logs") / cfg["pretrain_sweep"]
    EXPERIMENT = f"steady_state_graphmae_{name.removeprefix('steady_state_')}"
    FINETUNE_LRS = cfg["lrs"]
    MASK_RATIO = cfg.get("mask_ratio")
    SCRATCH = cfg["scratch"]


select_sweep(DEFAULT_SWEEP)

PRETRAIN_STEPS = 100_000
FINETUNE_STEPS = 15_000


def size_tag(shards, samples):
    return f"{shards}_{samples}" if samples else f"{shards}"


def pretrain_name(shards, samples):
    return f"pretrain_{size_tag(shards, samples)}"


def lr_tag(lr):
    return f"lr{lr:.0e}".replace("e-0", "e-")


def run_dir(run_name):
    log_dir = PRETRAIN_LOG_DIR if run_name.startswith("pretrain_") else LOG_DIR
    return log_dir / run_name


def last_ckpt(run_name):
    return run_dir(run_name) / "checkpoints" / "last.ckpt"


def best_ckpt(run_name):
    """Lowest val_rel_l2 checkpoint (the best-* ModelCheckpoint in finetune.yaml)."""
    ckpts = sorted((run_dir(run_name) / "checkpoints").glob("best-*.ckpt"))
    if len(ckpts) != 1:
        raise FileNotFoundError(f"expected one best-*.ckpt for {run_name}, found {len(ckpts)}")
    return ckpts[0]


def set_logging(config, run_name):
    csv, mlf = config["trainer"]["logger"]
    csv["init_args"]["name"] = run_dir(run_name).parent.name
    csv["init_args"]["version"] = run_name
    mlf["init_args"]["experiment_name"] = EXPERIMENT
    mlf["init_args"]["run_name"] = run_name


def set_run(config, run_name, gpu, shards, samples):
    config["trainer"]["devices"] = [gpu]
    set_logging(config, run_name)
    data = config["data"]["init_args"]
    data["max_shards"] = shards
    if samples:
        data["max_train_samples"] = samples
        data["drop_last"] = False


def done_marker(run_name):
    return run_dir(run_name) / "DONE"


def launch(subcommand, config, run_name, extra=(), dry_run=False):
    """Run main.py; resume a killed fit from its last.ckpt, and drop a DONE
    marker on success (last.ckpt alone is also written mid-run)."""
    extra = list(extra)
    if subcommand == "fit" and last_ckpt(run_name).exists():
        print(f"[resume] {run_name} from {last_ckpt(run_name)}")
        extra += ["--ckpt_path", str(last_ckpt(run_name))]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, dir=HERE
    ) as f:
        yaml.safe_dump(config, f, sort_keys=False)
        temp_config = f.name
    cmd = ["uv", "run", "main.py", subcommand, "--config", temp_config, *extra]
    try:
        print(" ".join(cmd), flush=True)
        if not dry_run:
            subprocess.run(cmd, check=True)
            done_marker(run_name).parent.mkdir(parents=True, exist_ok=True)
            done_marker(run_name).touch()
    finally:
        Path(temp_config).unlink()


# --------------------------------------------------------------------------- #
# Job builders: each returns (run_name, callable(gpu, dry_run))
# --------------------------------------------------------------------------- #
def pretrain_jobs():
    for shards, samples in PRETRAIN_SIZES:
        name = pretrain_name(shards, samples)

        def job(gpu, dry_run, name=name, shards=shards, samples=samples):
            config = yaml.safe_load(open("pretrain.yaml"))
            set_run(config, name, gpu, shards, samples)
            config["trainer"]["max_steps"] = PRETRAIN_STEPS
            if MASK_RATIO is not None:
                config["model"]["init_args"]["mask_ratio"] = MASK_RATIO
            launch("fit", config, name, dry_run=dry_run)

        yield name, job


def finetune_runs():
    """(run_name, pretrain_run_or_None, shards, samples, seed, frozen, lr)"""
    for seed in SEEDS:
        for lr in FINETUNE_LRS:
            lt = lr_tag(lr)
            for ft_shards, ft_samples in FINETUNE_SIZES:
                ft = size_tag(ft_shards, ft_samples)
                for pt_shards, pt_samples in PRETRAIN_SIZES:
                    pt = pretrain_name(pt_shards, pt_samples)
                    yield f"finetune_{ft}_{pt}_{lt}_seed{seed}", pt, ft_shards, ft_samples, seed, False, lr
                for pt_shards, pt_samples in FROZEN_FROM:
                    pt = pretrain_name(pt_shards, pt_samples)
                    yield f"finetune_frozen_{ft}_{pt}_{lt}_seed{seed}", pt, ft_shards, ft_samples, seed, True, lr
                if SCRATCH:
                    yield f"finetune_{ft}_nopretrain_{lt}_seed{seed}", None, ft_shards, ft_samples, seed, False, lr


def finetune_jobs():
    for name, pt, shards, samples, seed, frozen, lr in finetune_runs():

        def job(gpu, dry_run, name=name, pt=pt, shards=shards, samples=samples,
                seed=seed, frozen=frozen, lr=lr):
            config = yaml.safe_load(open("finetune.yaml"))
            set_run(config, name, gpu, shards, samples)
            config["trainer"]["max_steps"] = FINETUNE_STEPS
            config["seed_everything"] = seed
            model = config["model"]["init_args"]
            model["lr"] = lr
            if pt is not None:
                if not dry_run and not done_marker(pt).exists():
                    raise FileNotFoundError(f"{pt} not finished (run --phase pretrain first)")
                model["pretrained_ckpt"] = str(last_ckpt(pt))
            model["freeze_encoder"] = frozen
            launch("fit", config, name, dry_run=dry_run)

        yield name, job


def test_jobs():
    for name, *_ in finetune_runs():
        for split_name, data_dir, split in (
            ("val", DATA_DIR, "val"),
            ("oodpoly", OOD_DIR, "test"),
        ):
            test_name = f"test_{split_name}_{name}"

            def job(gpu, dry_run, name=name, test_name=test_name,
                    data_dir=data_dir, split=split):
                if not dry_run and not done_marker(name).exists():
                    raise FileNotFoundError(f"{name} not finished")
                ckpt = run_dir(name) / "checkpoints" / "best-*.ckpt" if dry_run else best_ckpt(name)
                config = yaml.safe_load(open("finetune.yaml"))
                config["trainer"]["devices"] = [gpu]
                set_logging(config, test_name)
                config["trainer"]["limit_test_batches"] = 1.0
                # Plot/checkpoint callbacks are fit-only; drop them for test
                config["trainer"]["callbacks"] = []
                config["model"]["init_args"]["pretrained_ckpt"] = None
                config["data"]["init_args"].update(
                    dataset_dir=data_dir, test_split=split, max_shards=-1
                )
                launch("test", config, test_name, ["--ckpt_path", str(ckpt)], dry_run=dry_run)

            yield test_name, job


PHASES = {"pretrain": pretrain_jobs, "finetune": finetune_jobs, "test": test_jobs}


def is_done(phase, name):
    return done_marker(name).exists()


def run_phase(phase, gpus, dry_run=False):
    jobs = queue.Queue()
    for name, job in PHASES[phase]():
        if is_done(phase, name) and not dry_run:
            print(f"[skip] {name} already done")
            continue
        jobs.put((name, job))
    print(f"\n=== {phase}: {jobs.qsize()} jobs on GPUs {gpus} ===\n", flush=True)

    lock = threading.Lock()
    failures = []

    def worker(gpu):
        while True:
            try:
                name, job = jobs.get_nowait()
            except queue.Empty:
                return
            print(f"\n{'=' * 50}\n[gpu {gpu}] {name}\n{'=' * 50}\n", flush=True)
            try:
                job(gpu, dry_run)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                print(f"[gpu {gpu}] FAILED: {name} ({e})", flush=True)
                with lock:
                    failures.append(name)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if failures:
        print(f"\n{phase}: {len(failures)} failed runs:")
        for name in failures:
            print(f"  - {name}")
    else:
        print(f"\n{phase}: all runs succeeded.")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", choices=list(SWEEPS), default=DEFAULT_SWEEP)
    parser.add_argument("--phase", choices=[*PHASES, "all"], default="all")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--dry-run", action="store_true", help="print commands only")
    args = parser.parse_args()

    os.chdir(HERE)  # configs, logs/ and mlflow.db are relative to this folder
    select_sweep(args.sweep)
    print(f"sweep {SWEEP}: logs in {LOG_DIR}, pretrain runs in {PRETRAIN_LOG_DIR}")

    if not args.dry_run:
        # Create the experiment up front; parallel runs racing to create it fail.
        import mlflow

        mlflow.set_tracking_uri(TRACKING_URI)
        if mlflow.get_experiment_by_name(EXPERIMENT) is None:
            mlflow.create_experiment(EXPERIMENT)

    phases = list(PHASES) if args.phase == "all" else [args.phase]
    for phase in phases:
        failed = run_phase(phase, args.gpus, args.dry_run)
        if failed and phase == "pretrain" and args.phase == "all":
            print("Pretraining failed; not starting finetune/test.")
            break
