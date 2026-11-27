"""Task #20: train the multi-class Dinomaly2 baseline at the smallest frozen resolution and save it.

Run from the repo root (after ``uv run modal setup`` and the one-time ``uv run modal volume create
project1-runs``; a job never creates that Volume)::

    $env:PYTHONUTF8 = "1"                        # Windows PowerShell, once per shell
    uv run modal run modal_jobs/train_392.py --seed 9 --dry-run     # local checks only, no launch
    uv run modal run --detach modal_jobs/train_392.py --seed 9      # the training, once
    uv run modal run modal_jobs/train_392.py --seed 9 --loadback <run-id>   # the load-back, once

Two launches are allowed under the issue cap, in this order:

1. ``main`` (without ``--loadback``) trains ``TRAIN_STEPS`` steps on the good train images of the
   three Casting classes (multi-class, batch 16) on ``GPU``. The run is logged through
   ``project1.tracking`` (MLflow file store on the Volume ``project1-mlflow``). Only if the loss is
   finite and went down by the rule of ``LOSS_CHECK_FRACTION`` does it write
   ``checkpoints/<run-id>/model.pt`` and ``run_metadata.json`` (the ``project1.contracts`` writer,
   once) on the Volume ``project1-runs``. The result goes to
   ``reports/baseline_392/results/<run-id>.json``, a stopped or failed run included.
2. ``--loadback <run-id>`` runs a separate job: it reads ``run_metadata.json`` with the contracts
   reader, loads the checkpoint and recomputes the loss on the fixed batch; the result goes to
   ``<run-id>.loadback.json``.

Before anything is billed, locally: the Dinomaly2 submodule is pinned and unedited, the frozen
config hash equals ``configs/round0.sha256``, ``split.json``'s sha256 verifies, the seed was passed
and is not ``split.seed``, no training result exists yet, and the worst case of the job fits under
``ISSUE_CAP_USD``. The same checks run again inside the container before any step. No metric is
computed, no dev image is used and the holdout is never opened (``CastingDataset`` is constructed
with ``train`` only; the job checks that no holdout access log appeared).

The pure parts (checks, timeouts, rule on the loss, records) are plain functions of this module and
are tested on a CPU by ``tests/test_baseline_report.py``; importing this file has no side effect.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import modal

from project1.core.contracts import (
    RUNS_VOLUME,
    TrainMetadata,
    checkpoint_dir,
    checkpoint_relpath,
    read_train_metadata,
    split_index,
    write_train_metadata,
)
from project1.core.contracts.paths import MODEL_FILE, RUN_METADATA_FILE
from project1.model import dinomaly2_adapter as adapter
from project1.ops.cost import (
    CPU_CORES,
    MEMORY_GIB,
    can_launch,
    cost_usd,
    latest_by_key,
    load_results,
    price_per_second,
    project_cost,
    sha256_file,
    spent_so_far,
    timeout_for,
)
from project1.ops.experiment_env import (
    MODAL_MAX_TIMEOUT_S,
    OverrideError,
    check_resolution,
    read_overrides,
)
from project1.ops.git import git_state
from project1.ops.run_checks import loss_decreased, loss_medians, smoke_resolution
from project1.ops.submodule import SUBMODULE_PATH, check_submodule
from project1.ops.tracking import MLFLOW_MOUNT, MLFLOW_VOLUME, RUNS_DIR, track_run

# --- experiment overrides (plan section 14, 2026-11-26): P1_* environment variables, read at
# import so that the Modal decorators below see them; none set = the #20 baseline values.
OVERRIDES = read_overrides(os.environ)

# --- the parameters of the issue (its Parameters table); every other module reads them from here
BACKBONE = (
    OVERRIDES.backbone or "dinov2reg_vit_small_14"
)  # owner decision 2026-11-25 (plan section 14, D1; O4)
TRAIN_STEPS = (
    OVERRIDES.steps or 10000
)  # owner decision 2026-11-25 (plan section 14, D2); upstream default is 40000 [P]
GPU = OVERRIDES.gpu or "L4"  # owner decision 2026-11-25 (plan section 14, D3)
# Warm-up, then constant (owner decision 2026-11-25). ``train_steps`` of the adapter builds exactly
# this schedule (``final_ratio=1.0``, ``warmup_epochs=WARMUP_ITERS``); the values are recorded in
# the result so the report prints what the job declared.
LR_SCHEDULE = {
    "final_ratio": 1.0,
    "warmup_iters": adapter.WARMUP_ITERS,
    "schedule_iters": adapter.SCHEDULE_ITERS,
}
ALLOC_ENV_VAR = "PYTORCH_CUDA_ALLOC_CONF"
CUDA_ALLOC_CONF = "expandable_segments:True"  # plan section 14 (2026-11-25); #77 gate PASS
ISSUE_CAP_USD = (
    OVERRIDES.cap_usd or 3.00
)  # owner decision 2026-11-24 (plan section 14); counted against the $50 cap
RUN_ID_PREFIX = OVERRIDES.experiment or "baseline"
LOADBACK_BATCH_RULE = "the first BATCH_SIZE train ids in sorted order, model in eval mode"
LOADBACK_TOLERANCE = 0.0  # exactly equal float32 loss values, same GPU type
LOSS_CHECK_FRACTION = 0.10  # no-decrease rule: median of the last 10% < median of the first 10%
NUM_WORKERS = 4  # as the smoke_392 job (removed, Refs #38)
LOADBACK_TIMEOUT_CEILING_S = 600  # loading a checkpoint and one batch takes minutes at most
LOADBACK_MIN_TIMEOUT_S = 120  # the load-back is not launched with less than this left

JOB_TRAIN, JOB_LOADBACK = "train", "loadback"
LOSS_METRIC = "loss"
LOSS_SCOPE = "train"
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "round0.yaml"
HASH_PATH = REPO_ROOT / "configs" / "round0.sha256"
SPLIT_PATH = REPO_ROOT / "split.json"
RESULTS_DIR = (
    REPO_ROOT / "reports" / "experiments" / OVERRIDES.experiment / "results"
    if OVERRIDES.active
    else REPO_ROOT / "reports" / "baseline_392" / "results"
)
SMOKE_RESULTS_DIR = REPO_ROOT / "reports" / "archive" / "smoke_392" / "results"

UPSTREAM_DIR = "/opt/Dinomaly2"
REMOTE_DIR = "/opt/project1"  # config, its recorded hash and split.json baked into the image
REMOTE_CONFIG = f"{REMOTE_DIR}/round0.yaml"
REMOTE_HASH = f"{REMOTE_DIR}/round0.sha256"
REMOTE_SPLIT = f"{REMOTE_DIR}/split.json"
DATA_MOUNT = "/data"
DATA_VOLUME = "hssiad-casting"
WEIGHTS_MOUNT = "/weights"
WEIGHTS_VOLUME = "project1-backbones"
WEIGHTS_DIR = f"{WEIGHTS_MOUNT}/backbones/weights"
RUNS_MOUNT = "/runs"
JOB_RESULTS_DIR = "job_results"  # on the runs Volume: a copy of each result, if the client is lost


class PreflightError(RuntimeError):
    """A check before the first training step failed; nothing was started."""


# =================================================================================================
# pure functions (CPU tests)
# =================================================================================================


def check_seed(seed: object, split_seed: int) -> int:
    """The training seed: an int that is not a bool and is not ``split.seed``."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise PreflightError(f"the training seed must be an integer job argument, got {seed!r}")
    if seed == split_seed:
        raise PreflightError(
            f"the training seed {seed} equals split.seed {split_seed}: they must be separate"
        )
    return seed


def preflight(
    config_path: Path, hash_path: Path, split_path: Path, seed: object
) -> tuple[dict, object]:
    """The checks before any step; returns ``(info, config)`` or raises ``PreflightError``.

    * the config hash computed from ``config_path`` equals the content of ``hash_path``;
    * ``split_path`` carries a sha256 that matches its content (``project1.split.verify_file``);
    * ``seed`` is an int and differs from ``split.seed``.
    """
    from project1.core.config import config_hash, load_config
    from project1.core.split import verify_file

    config = load_config(config_path)
    computed = config_hash(config)
    recorded = Path(hash_path).read_text(encoding="utf-8").strip()
    if computed != recorded:
        raise PreflightError(
            f"the config hash {computed} differs from the recorded frozen hash {recorded} "
            f"({hash_path}); the frozen config guard stops the job"
        )
    try:
        split_hash = verify_file(Path(split_path))
    except (OSError, ValueError) as exc:
        raise PreflightError(f"split.json does not verify: {exc}") from exc
    seed = check_seed(seed, config.split.seed)
    try:
        check_resolution(OVERRIDES.resolution, list(config.resolutions))
    except OverrideError as exc:
        raise PreflightError(str(exc)) from exc
    resolution = OVERRIDES.resolution or smoke_resolution(config.resolutions)
    if OVERRIDES.crop is not None:  # k2b A2m: native crops; the crop side is the model input size
        resolution = OVERRIDES.crop
    info = {
        "config_hash": computed,
        "recorded_config_hash": recorded,
        "config_ok": True,
        "split_hash": split_hash,
        "split_ok": True,
        "seed": seed,
        "seed_ok": True,
        "split_seed": config.split.seed,
        "resolution": resolution,
    }
    if OVERRIDES.active:
        info["experiment_overrides"] = dict(OVERRIDES.env)
    return info, config


def make_run_id(utc_stamp: str, gpu: str, backbone: str, resolution: int) -> str:
    """``baseline<resolution>-<UTC stamp>-<gpu>-<vit size>`` (``..._small_14`` -> ``small``)."""
    parts = backbone.split("_")
    size = parts[-2] if len(parts) >= 2 else backbone
    return f"{RUN_ID_PREFIX}{resolution}-{utc_stamp}-{gpu.lower()}-{size}"


def train_timeout_s() -> int:
    """Modal timeout of the training job: ``floor(cap / price per second)``, at most Modal's 24 h
    limit (the #20 baseline cap gives far less, so its timeout is unchanged)."""
    return timeout_for(GPU, ISSUE_CAP_USD, ceiling_s=MODAL_MAX_TIMEOUT_S)


def loadback_timeout_s(spent_usd: float) -> int:
    """Timeout of the load-back job: ``min(ceiling, floor(remaining cap / price))``.

    ``0`` when the remaining cap buys less than a second (the caller refuses to launch).
    """
    remaining = ISSUE_CAP_USD - spent_usd
    if remaining <= 0:
        return 0
    return min(LOADBACK_TIMEOUT_CEILING_S, int(remaining / price_per_second(GPU)))


def estimate_usd(smoke_results: list[dict], resolution: int) -> float | None:
    """[H] Cost of ``TRAIN_STEPS`` steps from the measured smoke step time (same GPU, backbone and
    resolution; model load and checkpoint not included), ``None`` without such a measurement."""
    base = latest_by_key(smoke_results).get((GPU, BACKBONE))
    if base is None or base["data"]["resolution"] != resolution:
        return None
    step = base["train"]["step_seconds"]["median"]
    return project_cost(
        base_step_seconds=step, base_tokens=1, tokens=1, steps=TRAIN_STEPS, gpu=GPU
    )["usd"]


def train_refusal(results_dir: Path, estimate: float | None) -> str | None:
    """A reason not to launch the training (``None`` when it may start)."""
    records = load_results(results_dir) if Path(results_dir).is_dir() else []
    earlier = [r["run_id"] for r in records if r.get("job") == JOB_TRAIN]
    if earlier:
        return (
            f"a training result exists ({', '.join(earlier)}); a rerun needs the owner's approval "
            f"from the reserve, logged on #55"
        )
    spent = spent_so_far(results_dir)
    worst = cost_usd(train_timeout_s(), GPU)
    if not can_launch(spent, worst, ISSUE_CAP_USD):
        return (
            f"spent ${spent:.3f} + worst case ${worst:.3f} of this job passes the cap of "
            f"${ISSUE_CAP_USD:.2f}"
        )
    if estimate is None:
        if OVERRIDES.allow_no_estimate:
            return None  # owner override (P1_ALLOW_NO_ESTIMATE=1): the timeout bounds the cost
        return "no measured smoke step time for this GPU, backbone and resolution: no estimate"
    if not can_launch(spent, estimate, ISSUE_CAP_USD):
        return f"the estimate ${estimate:.3f} does not fit the remaining cap"
    return None


def loadback_refusal(results_dir: Path, run_id: str) -> str | None:
    """A reason not to launch the load-back of ``run_id`` (``None`` when it may start)."""
    records = load_results(results_dir) if Path(results_dir).is_dir() else []
    trained = [r for r in records if r.get("job") == JOB_TRAIN and r["run_id"] == run_id]
    if not trained or not trained[0].get("ok"):
        return f"there is no successful training result for {run_id}: nothing to load back"
    if any(r.get("job") == JOB_LOADBACK and r["run_id"] == run_id for r in records):
        return f"a load-back result exists for {run_id}; another launch needs the owner's approval"
    if loadback_timeout_s(spent_so_far(results_dir)) < LOADBACK_MIN_TIMEOUT_S:
        return (
            f"the remaining cap buys less than {LOADBACK_MIN_TIMEOUT_S} s of {GPU}; "
            "another launch needs the owner's approval"
        )
    return None


def check_training(train: dict, steps: int) -> list[str]:
    """Problems that stop the job before any checkpoint is written (empty = go on).

    The loss must be finite at every step, all ``steps`` steps must have run, and the median of the
    last ``LOSS_CHECK_FRACTION`` of the steps must be **lower** than the median of the first
    ``LOSS_CHECK_FRACTION`` (a flat loss does not pass).
    """
    losses = train["losses"]
    if not train["loss_all_finite"] or any(v != v or abs(v) == float("inf") for v in losses):
        return [f"non-finite loss at step {(train.get('nonfinite_step') or 0) + 1}"]
    if len(losses) != steps:
        return [f"only {len(losses)} of {steps} steps ran"]
    if not loss_decreased(losses, LOSS_CHECK_FRACTION):
        first, last, n = loss_medians(losses, LOSS_CHECK_FRACTION)
        return [
            f"the loss did not decrease: median of the last {n} steps {last:.6g} is not lower "
            f"than the median of the first {n} steps {first:.6g}"
        ]
    return []


def finalize_training(
    train: dict, steps: int, run_dir: Path, save_checkpoint: Callable[[Path], None]
) -> list[str]:
    """Stop or save: nothing is created under ``run_dir`` unless ``check_training`` passes."""
    problems = check_training(train, steps)
    if problems:
        return problems
    save_checkpoint(run_dir)
    return []


def build_record(
    job: str,
    remote: dict | None,
    *,
    run_id: str,
    params: dict,
    config_sha256: str,
    submodule_commit: str | None,
    git_commit: str | None,
    git_dirty: bool | None,
    timeout_seconds: int,
    wall_seconds: float,
    error: str | None = None,
) -> dict:
    """The record of one launch (``<run-id>.json`` or ``<run-id>.loadback.json``).

    ``remote`` is what the container returned; ``None`` means the call raised or was interrupted
    (``error`` says why): ``ok`` is then False and the container-side fields are ``None``. The
    upper-bound cost is always set from the local wall time, so the budget counts the launch.
    """
    if remote is None:
        record: dict = {
            "ok": False,
            "problems": [error or "the remote call did not return a result"],
            "params": params,
            "seconds": None,
            "gpu_hours": None,
            "cost_usd_in_container": None,
        }
    else:
        record = dict(remote)
        record["gpu_hours"] = record["seconds"] / 3600
        record["cost_usd_in_container"] = cost_usd(record["seconds"], GPU)
    record.update(
        {
            "job": job,
            "params": params,
            "run_id": run_id,
            "gpu": GPU,
            "backbone": BACKBONE,
            "config_sha256": config_sha256,
            "submodule_commit": submodule_commit,
            "project_git_commit": git_commit,
            "project_git_dirty": git_dirty,
            "timeout_seconds": timeout_seconds,
            "wall_seconds": wall_seconds,
            "cost_usd_upper": cost_usd(wall_seconds, GPU),
        }
    )
    return record


def write_record(results_dir: Path, record: dict) -> Path:
    """``<run_id>.json`` (training) or ``<run_id>.loadback.json``; UTF-8, LF, sorted keys."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".loadback" if record["job"] == JOB_LOADBACK else ""
    path = results_dir / f"{record['run_id']}{suffix}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; a result file is never overwritten")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def run_parameters(seed: int, resolution: int, split_seed: int) -> dict:
    """The values the job declares (written to the result; the report prints them)."""
    return {
        "seed": seed,
        "split_seed": split_seed,
        "resolution": resolution,
        "steps": TRAIN_STEPS,
        "lr_schedule": dict(LR_SCHEDULE),
        "cuda_alloc_conf": CUDA_ALLOC_CONF,
        "cap_usd": ISSUE_CAP_USD,
        "batch_size": adapter.BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "dropout": adapter.DROPOUT,
        "ll_ratio": adapter.LL_RATIO,
        "ll_factor": adapter.LL_FACTOR,
        "loss_ramp_iters": adapter.LOSS_RAMP_ITERS,
        "grad_clip_norm": adapter.GRAD_CLIP_NORM,
        "loss_check_fraction": LOSS_CHECK_FRACTION,
        "loadback_batch_rule": LOADBACK_BATCH_RULE,
        "loadback_tolerance": LOADBACK_TOLERANCE,
        **k2b_parameters(),
    }


def k2b_parameters() -> dict:
    """The k2b flags of this run (``{}`` when none is set, so default records are unchanged)."""
    out: dict = {}
    if OVERRIDES.crop is not None:
        out["crop"] = OVERRIDES.crop
        out["crop_sampling"] = "uniform"
        out["input"] = "native-scale crops, no resize"
    if OVERRIDES.attn != "eager":
        out["attn_impl"] = OVERRIDES.attn
    if OVERRIDES.arm is not None:
        out["arm"] = OVERRIDES.arm
    return out


def k2b_tags(backbone: str) -> dict:
    """MLflow tags ``experiment``, ``arm``, ``backbone`` from ``P1_ARM`` (``{}`` when unset)."""
    if OVERRIDES.arm is None:
        return {}
    kaizen, arm = OVERRIDES.arm.split(":")
    return {"experiment": kaizen, "arm": arm, "backbone": backbone}


# =================================================================================================
# Modal app
# =================================================================================================


def _fail(message: str) -> None:
    print(f"\nFAILED: {message}", file=sys.stderr)
    sys.exit(1)


app = modal.App("project1-train-392")
data_volume = modal.Volume.from_name(DATA_VOLUME)  # must exist (task #14)
weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)
runs_volume = modal.Volume.from_name(RUNS_VOLUME)  # must exist: `modal volume create`
mlflow_volume = modal.Volume.from_name(MLFLOW_VOLUME)  # must exist (task #19)

# The first layers are those of the smoke_1022_retry job (removed, Refs #38); Modal reuses them.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(REPO_ROOT), groups=["dl"], extra_options="--no-dev")
    .env({ALLOC_ENV_VAR: CUDA_ALLOC_CONF, **OVERRIDES.env})  # same P1_* values in the container
    .add_local_dir(
        REPO_ROOT / SUBMODULE_PATH,
        UPSTREAM_DIR,
        ignore=["**/.git", "**/.idea", "**/__pycache__"],
    )
    .add_local_python_source("project1")
    .add_local_file(CONFIG_PATH, REMOTE_CONFIG)
    .add_local_file(HASH_PATH, REMOTE_HASH)
    .add_local_file(SPLIT_PATH, REMOTE_SPLIT)
)


_volumes = {
    DATA_MOUNT: data_volume,
    WEIGHTS_MOUNT: weights_volume,
    RUNS_MOUNT: runs_volume,
    MLFLOW_MOUNT: mlflow_volume,
}


def fixed_batch_loss(built: adapter.BuiltModel, dataset: object, device: str) -> tuple[float, list]:
    """Loss of the model (eval mode) on the first ``BATCH_SIZE`` train ids in sorted order.

    ``dataset.samples`` is sorted by id, so the batch is ``dataset[0:BATCH_SIZE]``. The value is
    upstream's ``global_cosine_hm_percent`` on the encoder/decoder features (the same function as
    in training; ``p`` only changes gradients, not the value). Returns the float32 loss as a Python
    float and the ids.
    """
    import torch

    adapter.add_upstream_to_path(built.upstream_dir)
    from utils import global_cosine_hm_percent

    n = min(adapter.BATCH_SIZE, len(dataset))
    ids = dataset.ids[:n]
    batch = torch.stack([dataset[i]["image"] for i in range(n)]).to(device)
    mean = torch.tensor(adapter.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(adapter.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    built.model.eval()
    en, de = built.model((batch - mean) / std)
    loss = global_cosine_hm_percent(en, de, p=adapter.LL_RATIO, factor=adapter.LL_FACTOR)
    return float(loss.item()), list(ids)


def _versions(torch_module: object) -> dict:
    import platform

    import numpy
    import torchvision

    torch = torch_module
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "torch_cuda": str(torch.version.cuda),
        "numpy": str(numpy.__version__),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


class TrainingStopped(RuntimeError):
    """Raised inside the tracked run so that MLflow ends it FAILED with the reason."""


def _train(params: dict) -> dict:
    """Body of the training job. Never raises: failures come back as ``problems``."""
    import hashlib
    import os
    import traceback

    t0 = time.monotonic()
    out: dict = {"job": JOB_TRAIN, "params": params, "problems": [], "ok": False}
    problems: list[str] = out["problems"]
    try:
        import torch

        from project1.core.data import CastingDataset

        device = "cuda"
        out["versions"] = _versions(torch)
        if not torch.cuda.is_available():
            problems.append("torch.cuda.is_available() is False")
            return out
        out["gpu_total_mib"] = torch.cuda.get_device_properties(0).total_memory / 2**20
        out["allocator_env"] = os.environ.get(ALLOC_ENV_VAR)
        out["allocator_backend"] = torch.cuda.get_allocator_backend()
        if out["allocator_env"] != CUDA_ALLOC_CONF:
            problems.append(f"{ALLOC_ENV_VAR} is {out['allocator_env']!r} in the container")
            return out

        # --- the same checks as before the launch, inside the container, before any step ---
        info, config = preflight(
            Path(REMOTE_CONFIG), Path(REMOTE_HASH), Path(REMOTE_SPLIT), params["seed"]
        )
        out["preflight_container"] = info
        if (
            info["config_hash"] != params["config_hash"]
            or info["split_hash"] != params["split_hash"]
        ):
            problems.append("the hashes in the container differ from those of the launch")
            return out
        print(
            f"{params['run_id']}: preflight ok in the container: config_hash "
            f"{info['config_hash']}, split_hash {info['split_hash']}, seed {info['seed']} "
            f"(split.seed {info['split_seed']}), resolution {info['resolution']}"
        )

        # --- data: train/good ids only ---
        data_volume.reload()
        split_file = Path(DATA_MOUNT) / "split.json"
        out["split_file_sha256"] = hashlib.sha256(split_file.read_bytes()).hexdigest()
        if out["split_file_sha256"] != params["split_file_sha256"]:
            problems.append("split.json on the Volume differs from the local one")
            return out
        res = params["resolution"]
        if OVERRIDES.crop is not None:  # k2b A2m: native crops, uniform origins
            from project1.core.data import NativeCropDataset

            train_ds = NativeCropDataset(DATA_MOUNT, split_file, "train", res, mode="uniform")
            fixed_ds = NativeCropDataset(DATA_MOUNT, split_file, "train", res, mode="center")
        else:
            train_ds = CastingDataset(DATA_MOUNT, split_file, "train", res)
            fixed_ds = train_ds
        ids = train_ds.ids
        parts = [i.split("/") for i in ids]
        in_split = set(ids) & set(split_index(split_file))
        out["data"] = {
            "train_images": len(ids),
            "per_class": dict(Counter(s.class_name for s in train_ds.samples)),
            "all_train_good": all(len(p) == 4 and p[1:3] == ["train", "good"] for p in parts),
            "none_in_split": not in_split,
            "split_sha256": train_ds.split_sha256,
            "resolution": res,
        }
        print(
            f"training ids: {len(ids)}; all <class>/train/good/...: "
            f"{out['data']['all_train_good']}; ids found in split.json (dev/holdout): "
            f"{len(in_split)}"
        )
        if not out["data"]["all_train_good"] or in_split:
            problems.append("the training set contains an id that is not train/good")
            return out

        with track_run(
            tracking_path=RUNS_DIR,
            run_id=params["run_id"],
            run_kind="train",
            config=config,
            split_path=REMOTE_SPLIT,
            seed=params["seed"],
            resolution=res,
            submodule_commit=params["submodule_commit"],
            git_commit=params["git_commit"],
            git_dirty=params["git_dirty"],
            gpu_type=GPU,
            extra_params={
                "backbone": params["backbone"],
                "steps": params["steps"],
                "cuda_alloc_conf": CUDA_ALLOC_CONF,
                "batch_size": adapter.BATCH_SIZE,
                "lr_schedule": json.dumps(LR_SCHEDULE),
                "train_images": len(ids),
                **{k: str(v) for k, v in k2b_parameters().items()},
            },
            extra_tags=k2b_tags(params["backbone"]),
            allow_kaizen_resolution=OVERRIDES.crop is not None,
        ) as run:
            out["mlflow"] = {"mlflow_run_id": run.mlflow_run_id, "store": "project1-mlflow:runs"}
            adapter.seed_everything(params["seed"])
            t_build = time.monotonic()
            built = adapter.build_model(
                UPSTREAM_DIR, params["backbone"], WEIGHTS_DIR, device, attn_impl=OVERRIDES.attn
            )
            weights_volume.commit()
            out["build_seconds"] = time.monotonic() - t_build
            if OVERRIDES.attn != "eager":  # k2b A1m: eager vs SDPA on fixed inputs, before training
                x = torch.stack([fixed_ds[i]["image"] for i in range(2)]).to(device)
                mean = torch.tensor(adapter.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
                std = torch.tensor(adapter.IMAGENET_STD, device=device).view(1, 3, 1, 1)
                out["attention_parity"] = adapter.attention_parity(built, (x - mean) / std)
                print(f"attention parity eager vs {OVERRIDES.attn}: {out['attention_parity']}")
                del x
                torch.cuda.empty_cache()
                if not out["attention_parity"]["within"]:
                    problems.append("SDPA parity outside its tolerance; no training")
                    raise TrainingStopped(problems[-1])
            out["model"] = {
                "backbone": params["backbone"],
                "trainable_params": built.n_trainable,
                "encoder_params": built.n_encoder,
            }
            loader = torch.utils.data.DataLoader(
                train_ds,
                batch_size=adapter.BATCH_SIZE,
                shuffle=True,
                num_workers=NUM_WORKERS,
                drop_last=True,
                persistent_workers=True,
                generator=torch.Generator().manual_seed(params["seed"]),
            )
            t_train = time.monotonic()
            try:
                out["train"] = adapter.train_steps(
                    built,
                    loader,
                    device,
                    steps=params["steps"],
                    schedule_iters=LR_SCHEDULE["schedule_iters"],
                )
            except torch.cuda.OutOfMemoryError as exc:
                out["train_oom"] = {
                    "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                }
                problems.append(f"CUDA out of memory: {str(exc)[:300]}")  # ok must be False
                raise TrainingStopped(problems[-1]) from exc
            out["train_seconds"] = time.monotonic() - t_train
            train = out["train"]
            for step, value in enumerate(train["losses"], start=1):
                if value == value and abs(value) != float("inf"):
                    run.log_metric(LOSS_METRIC, value, step=step, scope=LOSS_SCOPE)

            ckpt_dir = checkpoint_dir(params["run_id"], root=RUNS_MOUNT)

            def save_checkpoint(directory: Path) -> None:
                built.model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                value, batch_ids = fixed_batch_loss(built, fixed_ds, device)
                out["fixed_batch"] = {"ids": batch_ids, "loss": value, "mode": "eval"}
                run.log_metric("fixed_batch_loss", value, scope=LOSS_SCOPE)
                directory.mkdir(parents=True, exist_ok=False)  # never reuse a run id
                model_path = directory / MODEL_FILE
                torch.save(
                    {
                        "model_state_dict": built.model.state_dict(),
                        "run_id": params["run_id"],
                        "backbone": params["backbone"],
                        "steps": params["steps"],
                        "resolution": res,
                        "fixed_batch_loss": value,
                        "fixed_batch_ids": batch_ids,
                        **k2b_parameters(),
                    },
                    model_path,
                )
                out["checkpoint"] = {
                    "path": checkpoint_relpath(params["run_id"]),
                    "bytes": model_path.stat().st_size,
                    "sha256": sha256_file(model_path),
                }
                wall = time.monotonic() - t0
                metadata = TrainMetadata(
                    run_id=params["run_id"],
                    resolution=res,
                    config_hash=info["config_hash"],
                    split_hash=info["split_hash"],
                    submodule_commit=params["submodule_commit"],
                    git_commit=params["git_commit"],
                    git_dirty=params["git_dirty"],
                    seed=params["seed"],
                    backbone=params["backbone"],
                    steps=params["steps"],
                    gpu_type=GPU,
                    price_usd_per_second=price_per_second(GPU),
                    cuda_alloc_conf=CUDA_ALLOC_CONF,
                    wall_seconds=wall,
                    gpu_hours=wall / 3600,
                    cost_usd=cost_usd(wall, GPU),
                    checkpoint=checkpoint_relpath(params["run_id"]),
                )
                write_train_metadata(directory / RUN_METADATA_FILE, metadata)
                read_train_metadata(
                    directory / RUN_METADATA_FILE,
                    config_hash=info["config_hash"],
                    split_hash=info["split_hash"],
                )
                out["metadata_written"] = True

            problems += finalize_training(train, params["steps"], ckpt_dir, save_checkpoint)
            if problems:
                raise TrainingStopped("; ".join(problems))

        out["holdout_log_exists"] = Path("holdout_access.jsonl").exists()
        if out["holdout_log_exists"]:
            problems.append("a holdout access log exists: the holdout was opened")
    except TrainingStopped:
        pass  # the reason is in ``problems``; MLflow ended the run FAILED
    except Exception as exc:  # report, never crash silently or work around
        problems.append(f"{type(exc).__name__}: {str(exc)[:500]}")
        out["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        out["seconds"] = time.monotonic() - t0
        out.setdefault("holdout_log_exists", Path("holdout_access.jsonl").exists())
        for volume in (runs_volume, mlflow_volume):
            try:
                volume.commit()
            except Exception as exc:  # the result must still come back
                problems.append(f"volume commit failed: {type(exc).__name__}: {str(exc)[:200]}")
    out["ok"] = not problems
    try:  # a copy on the Volume, in case the launching client is lost before it writes the file
        copy = Path(RUNS_MOUNT) / JOB_RESULTS_DIR / f"{params['run_id']}.json"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(json.dumps(out, sort_keys=True, default=str), encoding="utf-8")
        runs_volume.commit()
    except Exception as exc:
        print(f"could not write the result copy to the Volume: {exc}")
    return out


def _loadback(params: dict) -> dict:
    """Body of the load-back job: read the metadata, load the checkpoint, recompute the loss."""
    import traceback

    t0 = time.monotonic()
    out: dict = {"job": JOB_LOADBACK, "params": params, "problems": [], "ok": False}
    problems: list[str] = out["problems"]
    try:
        import torch

        from project1.core.data import CastingDataset

        device = "cuda"
        out["versions"] = _versions(torch)
        if not torch.cuda.is_available():
            problems.append("torch.cuda.is_available() is False")
            return out
        info, _ = preflight(
            Path(REMOTE_CONFIG), Path(REMOTE_HASH), Path(REMOTE_SPLIT), params["seed"]
        )
        out["preflight_container"] = info
        if (
            info["config_hash"] != params["config_hash"]
            or info["split_hash"] != params["split_hash"]
        ):
            problems.append("the hashes in the container differ from those of the launch")
            return out

        runs_volume.reload()
        data_volume.reload()
        run_dir = checkpoint_dir(params["run_id"], root=RUNS_MOUNT)
        meta = read_train_metadata(
            run_dir / RUN_METADATA_FILE,
            config_hash=info["config_hash"],
            split_hash=info["split_hash"],
        )
        out["metadata_read_ok"] = True
        out["metadata"] = meta.model_dump(mode="json")
        model_path = Path(RUNS_MOUNT) / meta.checkpoint
        out["checkpoint"] = {
            "path": meta.checkpoint,
            "bytes": model_path.stat().st_size,
            "sha256": sha256_file(model_path),
        }
        out["checkpoint_sha256_matches"] = (
            out["checkpoint"]["sha256"] == params["checkpoint_sha256"]
        )
        if not out["checkpoint_sha256_matches"]:
            problems.append("the checkpoint file differs from the one the training job wrote")
            return out

        adapter.seed_everything(meta.seed)
        built = adapter.build_model(UPSTREAM_DIR, meta.backbone, WEIGHTS_DIR, device)
        saved = torch.load(model_path, map_location=device, weights_only=True)
        built.model.load_state_dict(saved["model_state_dict"], strict=True)
        dataset = CastingDataset(
            DATA_MOUNT, Path(DATA_MOUNT) / "split.json", "train", meta.resolution
        )
        value, batch_ids = fixed_batch_loss(built, dataset, device)
        out.update(
            {
                "batch_ids": batch_ids,
                "saved_loss": float(saved["fixed_batch_loss"]),
                "train_record_loss": float(params["train_record_loss"]),
                "recomputed_loss": value,
                "tolerance": LOADBACK_TOLERANCE,
            }
        )
        out["equal"] = abs(out["saved_loss"] - value) <= LOADBACK_TOLERANCE
        if batch_ids != saved["fixed_batch_ids"]:
            problems.append("the load-back batch ids differ from the saved ones")
        if not out["equal"]:
            problems.append(
                f"saved loss {out['saved_loss']!r} and recomputed loss {value!r} differ by "
                f"{abs(out['saved_loss'] - value)!r} (tolerance {LOADBACK_TOLERANCE!r}); the owner "
                "sets a tolerance, the engineer does not"
            )
        out["holdout_log_exists"] = Path("holdout_access.jsonl").exists()
        if out["holdout_log_exists"]:
            problems.append("a holdout access log exists: the holdout was opened")
    except Exception as exc:  # report, never crash silently or work around
        problems.append(f"{type(exc).__name__}: {str(exc)[:500]}")
        out["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        out["seconds"] = time.monotonic() - t0
    out["ok"] = not problems
    return out


@app.function(
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=train_timeout_s(),
    image=image,
    volumes=_volumes,
)
def train(params: dict) -> dict:
    return _train(params)


@app.function(
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=max(1, loadback_timeout_s(spent_so_far(RESULTS_DIR))),
    image=image,
    volumes=_volumes,
)
def loadback_job(params: dict) -> dict:
    return _loadback(params)


def _launch(job: str, function: modal.Function, params: dict, **record_args: object) -> dict:
    """Call the remote function and build the record (a lost client is a failed record)."""
    t0 = time.monotonic()
    remote, error = None, None
    try:
        remote = function.remote(params)
    except BaseException as exc:  # timeout, lost connection, Ctrl-C: still record the launch
        error = f"{type(exc).__name__}: {str(exc)[:300] or 'no message'}"
    return build_record(
        job,
        remote,
        params=params,
        error=error,
        wall_seconds=time.monotonic() - t0,
        **record_args,
    )


def train_baseline(seed: int, dry_run: bool) -> None:
    """Train the baseline. ``--seed`` is required (9); ``--dry-run`` only runs the checks."""
    pin = check_submodule(REPO_ROOT)
    if not pin.ok:
        _fail(" ".join(pin.problems))
    try:
        info, _ = preflight(CONFIG_PATH, HASH_PATH, SPLIT_PATH, seed)
    except PreflightError as exc:
        _fail(str(exc))
    print(
        f"preflight ok: config_hash {info['config_hash']} == recorded frozen hash; split_hash "
        f"{info['split_hash']} verifies; seed {info['seed']} != split.seed {info['split_seed']}; "
        f"resolution {info['resolution']}"
    )
    estimate = estimate_usd(load_results(SMOKE_RESULTS_DIR), info["resolution"])
    refusal = train_refusal(RESULTS_DIR, estimate)
    timeout = train_timeout_s()
    print(
        f"{GPU}, {BACKBONE}, {TRAIN_STEPS} steps; timeout {timeout} s (worst case "
        f"${cost_usd(timeout, GPU):.3f}); [H] estimate "
        f"{'n/a' if estimate is None else f'${estimate:.3f}'}; cap ${ISSUE_CAP_USD:.2f}"
    )
    if refusal:
        _fail(f"refused: {refusal}")
    if dry_run:
        print("dry run: nothing launched")
        return

    git_commit, git_dirty = git_state(REPO_ROOT)
    if git_commit is None or git_dirty is None:
        _fail("git cannot report the commit and the dirty flag; the run would be incomplete")
    run_id = make_run_id(
        datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"), GPU, BACKBONE, info["resolution"]
    )
    params = {
        "run_id": run_id,
        "backbone": BACKBONE,
        "config_hash": info["config_hash"],
        "split_hash": info["split_hash"],
        "split_file_sha256": sha256_file(SPLIT_PATH),
        "submodule_commit": pin.recorded,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        **run_parameters(seed, info["resolution"], info["split_seed"]),
    }
    print(f"launching {run_id}")
    record = _launch(
        JOB_TRAIN,
        train,
        params,
        run_id=run_id,
        config_sha256=info["config_hash"],
        submodule_commit=pin.recorded,
        git_commit=git_commit,
        git_dirty=git_dirty,
        timeout_seconds=timeout,
    )
    record["preflight"] = info
    record["split_hash"] = info["split_hash"]
    path = write_record(RESULTS_DIR, record)
    print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")
    print(
        f"wall {record['wall_seconds']:.1f} s = ${record['cost_usd_upper']:.3f} (upper bound)"
        + (
            ""
            if record["seconds"] is None
            else f"; in-container {record['seconds']:.1f} s = {record['gpu_hours']:.4f} GPU-h = "
            f"${record['cost_usd_in_container']:.3f}"
        )
    )
    if not record["ok"]:
        for problem in record["problems"]:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        _fail("; ".join(record["problems"]))
    print(f"OK: checkpoint {record['checkpoint']['path']} and run_metadata.json written")


def load_back(run_id: str, seed: int) -> None:
    """Load the checkpoint of ``run_id`` back in a separate job; recompute the fixed-batch loss."""
    pin = check_submodule(REPO_ROOT)
    if not pin.ok:
        _fail(" ".join(pin.problems))
    refusal = loadback_refusal(RESULTS_DIR, run_id)
    if refusal:
        _fail(f"refused: {refusal}")
    trained = json.loads((RESULTS_DIR / f"{run_id}.json").read_text(encoding="utf-8"))
    if seed != trained["params"]["seed"]:
        _fail(
            f"--seed {seed} differs from the seed of the training record "
            f"{trained['params']['seed']}"
        )
    try:
        info, _ = preflight(CONFIG_PATH, HASH_PATH, SPLIT_PATH, seed)
    except PreflightError as exc:
        _fail(str(exc))
    if (
        info["config_hash"] != trained["config_sha256"]
        or info["split_hash"] != trained["split_hash"]
    ):
        _fail("the config or split hash differs from the training record")
    git_commit, git_dirty = git_state(REPO_ROOT)
    timeout = loadback_timeout_s(spent_so_far(RESULTS_DIR))
    params = {
        "run_id": run_id,
        "seed": seed,
        "config_hash": info["config_hash"],
        "split_hash": info["split_hash"],
        "train_record_loss": trained["fixed_batch"]["loss"],
        "checkpoint_sha256": trained["checkpoint"]["sha256"],
        "tolerance": LOADBACK_TOLERANCE,
        "batch_rule": LOADBACK_BATCH_RULE,
    }
    print(f"loading back {run_id}; timeout {timeout} s (worst case ${cost_usd(timeout, GPU):.3f})")
    record = _launch(
        JOB_LOADBACK,
        loadback_job,
        params,
        run_id=run_id,
        config_sha256=info["config_hash"],
        submodule_commit=pin.recorded,
        git_commit=git_commit,
        git_dirty=git_dirty,
        timeout_seconds=timeout,
    )
    path = write_record(RESULTS_DIR, record)
    print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")
    if record.get("recomputed_loss") is not None:
        print(
            f"saved loss {record['saved_loss']!r}; recomputed loss {record['recomputed_loss']!r}; "
            f"tolerance {LOADBACK_TOLERANCE!r}; equal: {record.get('equal')}"
        )
    if not record["ok"]:
        for problem in record["problems"]:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        _fail("; ".join(record["problems"]))
    print("OK: the checkpoint loads and reproduces the saved loss")


@app.local_entrypoint()
def main(seed: int, dry_run: bool = False, loadback: str = "") -> None:
    """The one entrypoint. ``--seed`` is required (the baseline uses 9).

    ``--dry-run`` only runs the checks. ``--loadback <run-id>`` runs the second launch (the
    load-back job of that run) instead of the training; ``--seed`` must then equal the seed of
    the training record.
    """
    if loadback:
        load_back(loadback, seed)
    else:
        train_baseline(seed, dry_run)
