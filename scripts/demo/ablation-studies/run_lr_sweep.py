# LR / LLRD ablation on the 64-sample finetune case, pretrained vs scratch.
# Variants per base lr:
#   - scratch            (uniform lr)
#   - pretrained         (uniform lr)
#   - pretrained + LLRD  (per-layer decay via LLRDCallback -- see llrd.py;
#                         yaml optimizer block stays and provides base lr/wd)

import queue
import threading

from run_sweep_pretrain_parallel import run_finetuning, run_finetuning_nopretrain

GPUS = [0, 1, 2, 3, 5, 6, 7]
SEED = 42

# finetune data setting under investigation
FT_SHARDS = 1
FT_SAMPLES = 64

# which pretrain checkpoint to finetune from (matches run name "pretrain_100")
PRETRAINED_SHARDS = 100
PRETRAINED_SAMPLES = None

EXPERIMENT = "lr_ablation"

STEPS = 5000  # 20000 # Tune this down
BASE_LRS = [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
LLRD_DECAYS = [0.75]  # Can change smaller to do basically fixed early layers
WARMUPS = [500]


def make_override(lr, layer_decay=None, warmup=None):
    def _override(config):
        config["trainer"]["logger"][0]["init_args"]["name"] = EXPERIMENT
        config["trainer"]["logger"][1]["init_args"]["experiment_name"] = EXPERIMENT
        config["optimizer"]["init_args"]["lr"] = lr

        # always log LR so every arm has a verifiable curve
        config["trainer"]["callbacks"].append(
            {
                "class_path": "lightning.pytorch.callbacks.LearningRateMonitor",
                "init_args": {"logging_interval": "step"},
            }
        )
        if layer_decay is not None:
            # appended after LoadBackbone so callbacks[2] index is untouched
            config["trainer"]["callbacks"].append(
                {
                    "class_path": "leads_foundry.callbacks.llrd.LLRDCallback",
                    "init_args": {"layer_decay": layer_decay},
                }
            )
        if warmup is not None:
            config["trainer"]["callbacks"].append(
                {
                    "class_path": "leads_foundry.callbacks.warmup.WarmupCallback",
                    "init_args": {"warmup_steps": warmup},
                }
            )

    return _override


def tags(lr, layer_decay=None, warmup=None):
    t = f"_lr{lr_tag(lr)}"
    if layer_decay is not None:
        t += f"_llrd{layer_decay}"
    if warmup is not None:
        t += f"_w{warmup}"
    return t


def lr_tag(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


if __name__ == "__main__":
    import mlflow

    mlflow.set_tracking_uri("./mlruns")  # must match tracking_uri in the yaml
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT)

    jobs = queue.Queue()

    for lr in BASE_LRS:
        # arm 1: scratch, uniform lr, no warmup
        suffix = tags(lr)
        jobs.put(
            (
                f"scratch{suffix}",
                run_finetuning_nopretrain,
                dict(
                    shards=FT_SHARDS,
                    train_samples=FT_SAMPLES,
                    max_steps=STEPS,
                    seed=SEED,
                    run_suffix=suffix,
                    config_overrides=make_override(lr),
                ),
            )
        )

        # shared kwargs for the pretrained arms
        pt = dict(
            shards=FT_SHARDS,
            train_samples=FT_SAMPLES,
            pretrained_shards=PRETRAINED_SHARDS,
            pretrained_train_samples=PRETRAINED_SAMPLES,
            max_steps=STEPS,
            seed=SEED,
        )

        # arm 2: pretrained, uniform lr, no warmup  (pathology baseline)
        suffix = tags(lr)
        jobs.put(
            (
                f"pretrained{suffix}",
                run_finetuning,
                dict(**pt, run_suffix=suffix, config_overrides=make_override(lr)),
            )
        )

        # arm 3: pretrained, uniform lr, +warmup  (isolates warmup)
        for w in WARMUPS:
            suffix = tags(lr, warmup=w)
            jobs.put(
                (
                    f"pretrained{suffix}",
                    run_finetuning,
                    dict(
                        **pt,
                        run_suffix=suffix,
                        config_overrides=make_override(lr, warmup=w),
                    ),
                )
            )

        # arm 4: pretrained, LLRD + warmup
        for d in LLRD_DECAYS:
            for w in WARMUPS:
                suffix = tags(lr, layer_decay=d, warmup=w)
                jobs.put(
                    (
                        f"pretrained{suffix}",
                        run_finetuning,
                        dict(
                            **pt,
                            run_suffix=suffix,
                            config_overrides=make_override(lr, layer_decay=d, warmup=w),
                        ),
                    )
                )

    failures = []
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                name, func, kwargs = jobs.get_nowait()
            except queue.Empty:
                return
            print(f"\n{'=' * 50}\n[gpu {gpu}] {name}\n{'=' * 50}\n")
            try:
                func(device=gpu, **kwargs)
            except Exception as e:  # noqa: BLE001 -- keep the sweep alive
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
        print(f"Ablation finished with {len(failures)} failures:")
        for name in failures:
            print(f"  - {name}")
    else:
        print("Ablation finished; all runs succeeded.")
    print(f"{'=' * 50}\n")
