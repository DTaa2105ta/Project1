"""Task #17: Dinomaly2 smoke test at 392 px (short training + a few dev images of inference).

Run from the repo root (after ``uv run modal setup``; see docs/modal-guide.md, parts 1-2)::

    $env:PYTHONUTF8 = "1"        # Windows PowerShell, once per shell
    uv run modal run modal_jobs/smoke_392.py --gpu L4 --backbone dinov2reg_vit_small_14

Options: ``--gpu T4|L4`` (one function per GPU, see below), ``--backbone
dinov2reg_vit_small_14|dinov2reg_vit_base_14``, ``--steps 300``, ``--seed 9``, ``--per-group 2``.

What it does
------------
1. Locally, before anything is built or billed: the Dinomaly2 submodule is present, pinned and
   unedited (``project1.dinomaly2_check``); ``configs/round0.yaml`` still matches
   ``configs/round0.sha256``; the frozen resolutions contain the smoke resolution (392); the
   issue's remaining budget covers the job's worst case (``project1.smoke_test``).
2. On a GPU: trains ``--steps`` steps on the Casting **train** images (all good images of the
   three classes, multi-class, batch 16), then runs inference on ``--per-group`` dev images per
   (class, label), one at a time, after one warm-up call. Records loss, seconds per step, data
   wait, peak VRAM, seconds per image, GPU-hours and cost.
3. Writes ``reports/smoke_392/results/<run-id>.json`` (also for a failed run: the failure and its
   evidence are results too) and prints the table.

Smoke test, not a baseline: **no checkpoint is saved**, no metric is computed, the holdout is never
opened (``CastingDataset`` is only constructed with ``train`` and ``dev``; the job checks that no
holdout access log appeared). The two GPU functions exist because Modal fixes the GPU when the
function is defined; the shared body is ``_run``. Job timeouts come from the issue cap
(``project1.smoke_test.timeout_for``).
"""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

from project1.analysis.dinomaly2_check import SUBMODULE_PATH, check_submodule
from project1.analysis.smoke_test import (
    CPU_CORES,
    ISSUE_CAP_USD,
    MEMORY_GIB,
    SHARE_USD,
    can_launch,
    cost_usd,
    finalize_result,
    git_state,
    make_run_id,
    render_results_table,
    smoke_resolution,
    spent_so_far,
    timeout_for,
    write_result,
)
from project1.analysis.volume_counts import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "round0.yaml"
HASH_PATH = REPO_ROOT / "configs" / "round0.sha256"
SPLIT_PATH = REPO_ROOT / "split.json"
RESULTS_DIR = REPO_ROOT / "reports" / "smoke_392" / "results"

UPSTREAM_DIR = "/opt/Dinomaly2"
DATA_MOUNT = "/data"
DATA_VOLUME = "hssiad-casting"
WEIGHTS_MOUNT = "/weights"
WEIGHTS_VOLUME = "project1-backbones"
GPUS = ("T4", "L4")
NUM_WORKERS = 4


def _fail(message: str) -> None:
    print(f"\nFAILED: {message}", file=sys.stderr)
    sys.exit(1)


if modal.is_local():
    _pin = check_submodule(REPO_ROOT)
    if not _pin.ok:
        _fail(" ".join(_pin.problems))
else:
    _pin = None

app = modal.App("project1-smoke-392")
data_volume = modal.Volume.from_name(DATA_VOLUME)  # must exist (task #14)
weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)

# Same definition as modal_jobs/dinomaly2_check.py, so Modal reuses its cached image layers.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(REPO_ROOT), groups=["dl"], extra_options="--no-dev")
    .add_local_dir(
        REPO_ROOT / SUBMODULE_PATH,
        UPSTREAM_DIR,
        ignore=["**/.git", "**/.idea", "**/__pycache__"],
    )
    .add_local_python_source("project1")
)
_volumes = {DATA_MOUNT: data_volume, WEIGHTS_MOUNT: weights_volume}


def _run(params: dict) -> dict:
    """Body of the GPU job. Never raises: failures come back as ``problems`` plus a traceback."""
    import platform
    import subprocess
    import traceback

    t0 = time.monotonic()
    out: dict = {"params": params, "problems": [], "ok": False}
    problems: list[str] = out["problems"]
    try:
        import numpy
        import torch
        import torchvision

        from project1.analysis.smoke_test import pick_dev_ids
        from project1.core.data import CastingDataset
        from project1.model import dinomaly2_adapter as adapter

        device = "cuda"
        out["versions"] = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "torch_cuda": str(torch.version.cuda),
            "numpy": str(numpy.__version__),
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        out["nvidia_smi"] = smi.stdout.strip() or f"failed: {smi.stderr.strip()}"
        if not torch.cuda.is_available():
            problems.append("torch.cuda.is_available() is False")
            return out
        total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
        out["gpu_total_mib"] = total_mib

        # --- data ------------------------------------------------------------------------
        data_volume.reload()
        split_file = Path(DATA_MOUNT) / "split.json"
        import hashlib

        split_sha = hashlib.sha256(split_file.read_bytes()).hexdigest()
        out["split_file_sha256"] = split_sha
        if split_sha != params["split_file_sha256"]:
            problems.append("split.json on the Volume differs from the local one")
            return out
        res = params["resolution"]
        train_ds = CastingDataset(DATA_MOUNT, split_file, "train", res)
        dev_ds = CastingDataset(DATA_MOUNT, split_file, "dev", res)
        pick = pick_dev_ids(dev_ds.samples, params["per_group"])
        index_of = {s.id: i for i, s in enumerate(dev_ds.samples)}
        dev_indices = [index_of[i] for i in pick.ids]
        out["data"] = {
            "train_images": len(train_ds),
            "dev_images_total": len(dev_ds),
            "dev_images_used": len(dev_indices),
            "dev_per_class_label": pick.per_group,
            "split_sha256": train_ds.split_sha256,
            "resolution": res,
        }

        # --- model -----------------------------------------------------------------------
        adapter.seed_everything(params["seed"])
        t_build = time.monotonic()
        built = adapter.build_model(
            UPSTREAM_DIR, params["backbone"], f"{WEIGHTS_MOUNT}/backbones/weights", device
        )
        weights_volume.commit()
        out["build_seconds"] = time.monotonic() - t_build
        out["model"] = {
            "backbone": params["backbone"],
            "trainable_params": built.n_trainable,
            "encoder_params": built.n_encoder,
        }

        # --- training --------------------------------------------------------------------
        generator = torch.Generator().manual_seed(params["seed"])
        loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=adapter.BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            drop_last=True,
            persistent_workers=True,
            generator=generator,
        )
        t_train = time.monotonic()
        try:
            out["train"] = adapter.train_steps(built, loader, device, steps=params["steps"])
        except torch.cuda.OutOfMemoryError as exc:
            problems.append(f"CUDA out of memory during training: {str(exc)[:300]}")
            out["train_oom"] = {
                "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "gpu_total_mib": total_mib,
            }
            return out
        out["train_seconds"] = time.monotonic() - t_train
        if not out["train"]["loss_all_finite"]:
            problems.append(f"non-finite loss at step {out['train']['nonfinite_step']}")
            return out

        # --- inference -------------------------------------------------------------------
        t_inf = time.monotonic()
        out["inference"] = adapter.infer_images(built, dev_ds, dev_indices, device, resolution=res)
        out["inference_seconds"] = time.monotonic() - t_inf
        if not out["inference"]["outputs_all_finite"]:
            problems.append("inference produced NaN/Inf")
        if not out["inference"]["map_shapes_ok"]:
            problems.append("anomaly map has an unexpected shape")

        # --- holdout discipline ----------------------------------------------------------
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
    gpu="T4",
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=timeout_for("T4", SHARE_USD),
    image=image,
    volumes=_volumes,
)
def smoke_t4(params: dict) -> dict:
    return _run(params)


@app.function(
    gpu="L4",
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=timeout_for("L4", SHARE_USD),
    image=image,
    volumes=_volumes,
)
def smoke_l4(params: dict) -> dict:
    return _run(params)


_FUNCTIONS = {"T4": smoke_t4, "L4": smoke_l4}


@app.local_entrypoint()
def main(
    gpu: str = "L4",
    backbone: str = "dinov2reg_vit_small_14",
    steps: int = 300,
    seed: int = 9,
    per_group: int = 2,
) -> None:
    from project1.core.config import config_hash, load_config

    assert _pin is not None and _pin.ok  # guaranteed by the import-time check above
    if gpu not in _FUNCTIONS:
        _fail(f"--gpu must be one of {sorted(_FUNCTIONS)}, got {gpu!r}")
    if not (1 <= steps <= 2000):
        _fail(f"--steps must be in 1..2000 for a smoke test, got {steps}")

    cfg = load_config(CONFIG_PATH)
    chash = config_hash(cfg)
    if chash != HASH_PATH.read_text(encoding="utf-8").strip():
        _fail("configs/round0.yaml no longer matches configs/round0.sha256 (frozen config guard)")
    resolution = smoke_resolution(cfg.resolutions)  # smallest frozen resolution; no literal here

    try:
        timeout = timeout_for(gpu, SHARE_USD)
    except ValueError as exc:
        _fail(str(exc))
    worst = cost_usd(timeout, gpu)
    spent = spent_so_far(RESULTS_DIR)
    if not can_launch(spent, worst):
        _fail(
            f"budget: ${spent:.3f} already spent + worst case ${worst:.3f} of this job exceeds the "
            f"${ISSUE_CAP_USD:.2f} cap of issue #17; a rerun needs the owner's approval"
        )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = make_run_id(stamp, gpu, backbone, resolution)
    params = {
        "run_id": run_id,
        "gpu": gpu,
        "backbone": backbone,
        "steps": steps,
        "seed": seed,
        "per_group": per_group,
        "resolution": resolution,
        "split_file_sha256": sha256_file(SPLIT_PATH),
    }
    print(
        f"{run_id}: {gpu}, {backbone}, {steps} steps, seed {seed}; timeout {timeout} s "
        f"(worst case ${worst:.3f}; spent so far ${spent:.3f} of ${ISSUE_CAP_USD:.2f})"
    )

    git_commit, git_dirty = git_state(REPO_ROOT)
    t0 = time.monotonic()
    remote, error = None, None
    try:
        remote = _FUNCTIONS[gpu].remote(params)
    except BaseException as exc:  # timeout, lost connection, Ctrl-C: still record the run
        error = f"{type(exc).__name__}: {str(exc)[:300] or 'no message'}"
    wall = time.monotonic() - t0

    res = finalize_result(
        remote,
        run_id=run_id,
        gpu=gpu,
        backbone=backbone,
        params=params,
        config_sha256=chash,
        submodule_commit=_pin.recorded,
        git_commit=git_commit,
        git_dirty=git_dirty,
        timeout_seconds=timeout,
        wall_seconds=wall,
        error=error,
    )
    path = write_result(RESULTS_DIR, res)
    print(f"wrote {path.relative_to(REPO_ROOT)}")

    if res["seconds"] is None:
        print(
            f"wall {wall:.1f} s = ${res['cost_usd_upper']:.3f} (upper bound, no in-container time)"
        )
    else:
        print(
            f"in-container {res['seconds']:.1f} s = {res['gpu_hours']:.4f} GPU-h = "
            f"${res['cost_usd_in_container']:.3f}; wall {wall:.1f} s = "
            f"${res['cost_usd_upper']:.3f} (GPU + reserved CPU + memory, Modal list prices)"
        )
    if res["ok"]:
        print(render_results_table([res]))
        print("\nOK: trained, inferred, outputs finite.")
    else:
        for problem in res["problems"]:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        _fail("; ".join(res["problems"]))
