"""Task #18: Dinomaly2 smoke test at the larger frozen resolutions, one job per (resolution, GPU).

Run from the repo root (after ``uv run modal setup``), one job at a time, in the order of
``project1.smoke_highres.jobs``::

    $env:PYTHONUTF8 = "1"        # Windows PowerShell, once per shell
    uv run modal run modal_jobs/smoke_highres.py --gpu L4 --resolution <R> --seed 9

``--gpu`` is ``L4`` or ``L40S`` (one function per GPU, ``smoke_l4`` and ``smoke_l40s``),
``--resolution`` one of the frozen resolutions except the smallest, ``--seed`` is required.

The body ``_run`` is a copy of ``modal_jobs/smoke_392.py::_run`` (two Modal modules cannot share
one), with the same order of steps; the only addition is the position check
(``project1.smoke_highres.inspect_positions``) between building the model and training. The
training length, batch size, backbone, dev images and seed are those of #17; nothing about memory
is changed (no allocator flag, no checkpointing, no mixed precision): a run that does not fit is
recorded as it is.

Before anything is built or billed, locally: the submodule is pinned and unedited,
``configs/round0.yaml`` still matches ``configs/round0.sha256``, and
``project1.smoke_highres.launch_check`` returns no refusal (job in the list and in order, not
done, rerun rules, seed, issue cap). The result goes to
``reports/smoke_highres/results/<run-id>.json`` through ``smoke_test.finalize_result`` and
``smoke_test.write_result``, a failed run included.
No checkpoint is saved, no metric is computed, the holdout is never opened.
"""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

from project1.analysis import smoke_highres as hr
from project1.analysis.dinomaly2_check import SUBMODULE_PATH, check_submodule
from project1.analysis.smoke_test import (
    CPU_CORES,
    MEMORY_GIB,
    finalize_result,
    git_state,
    load_results,
    make_run_id,
    render_results_table,
    write_result,
)
from project1.analysis.volume_counts import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "round0.yaml"
HASH_PATH = REPO_ROOT / "configs" / "round0.sha256"
SPLIT_PATH = REPO_ROOT / "split.json"
RESULTS_DIR = REPO_ROOT / "reports" / "smoke_highres" / "results"

UPSTREAM_DIR = "/opt/Dinomaly2"
DATA_MOUNT = "/data"
DATA_VOLUME = "hssiad-casting"
WEIGHTS_MOUNT = "/weights"
WEIGHTS_VOLUME = "project1-backbones"


def _fail(message: str) -> None:
    print(f"\nFAILED: {message}", file=sys.stderr)
    sys.exit(1)


if modal.is_local():
    _pin = check_submodule(REPO_ROOT)
    if not _pin.ok:
        _fail(" ".join(_pin.problems))
else:
    _pin = None

app = modal.App("project1-smoke-highres")
data_volume = modal.Volume.from_name(DATA_VOLUME)  # must exist (task #14)
weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)

# Same definition as modal_jobs/smoke_392.py, so Modal reuses its cached image layers.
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

        # --- position check (the only step added to the #17 body) ---------------------------
        out["positions"] = hr.inspect_positions(built.model, res, device)
        mismatch = hr.positions_problem(out["positions"], res)
        if mismatch:
            problems.append(mismatch)

        # --- training --------------------------------------------------------------------
        generator = torch.Generator().manual_seed(params["seed"])
        loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=adapter.BATCH_SIZE,
            shuffle=True,
            num_workers=hr.NUM_WORKERS,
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
    gpu="L4",
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=hr.job_timeout("L4"),
    image=image,
    volumes=_volumes,
)
def smoke_l4(params: dict) -> dict:
    return _run(params)


@app.function(
    gpu="L40S",
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=hr.job_timeout("L40S"),
    image=image,
    volumes=_volumes,
)
def smoke_l40s(params: dict) -> dict:
    return _run(params)


_FUNCTIONS = {"L4": smoke_l4, "L40S": smoke_l40s}
assert set(_FUNCTIONS) == set(hr.GPUS), "one GPU function per entry of smoke_highres.GPUS"


@app.local_entrypoint()
def main(gpu: str, resolution: int, seed: int) -> None:
    from project1.core.config import config_hash, load_config

    assert _pin is not None and _pin.ok  # guaranteed by the import-time check above

    cfg = load_config(CONFIG_PATH)
    chash = config_hash(cfg)
    if chash != HASH_PATH.read_text(encoding="utf-8").strip():
        _fail("configs/round0.yaml no longer matches configs/round0.sha256 (frozen config guard)")

    results = load_results(RESULTS_DIR) if RESULTS_DIR.is_dir() else []
    refusals = hr.launch_check(
        resolution=resolution,
        gpu=gpu,
        seed=seed,
        results=results,
        resolutions=list(cfg.resolutions),
    )
    if refusals:
        _fail(
            f"refused ({', '.join(refusals)}) for ({resolution} px, {gpu}, seed {seed}); "
            f"spent so far ${hr.spent_usd(results):.3f} of ${hr.ISSUE_CAP_USD:.2f}; jobs in order: "
            f"{hr.jobs(list(cfg.resolutions))}"
        )

    timeout = hr.job_timeout(gpu)
    worst = hr.worst_case_usd(gpu)
    spent = hr.spent_usd(results)
    attempt = len(hr.attempts_of(results, resolution, gpu)) + 1
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = make_run_id(stamp, gpu, hr.BACKBONE, resolution)
    params = {
        "run_id": run_id,
        "gpu": gpu,
        "backbone": hr.BACKBONE,
        "steps": hr.STEPS,
        "seed": seed,
        "per_group": hr.PER_GROUP,
        "resolution": resolution,
        "split_file_sha256": sha256_file(SPLIT_PATH),
        "attempt": attempt,
    }
    print(
        f"{run_id}: {gpu}, {resolution} px, attempt {attempt}, {hr.BACKBONE}, {hr.STEPS} steps, "
        f"seed {seed}; timeout {timeout} s (worst case ${worst:.3f}; spent so far ${spent:.3f} "
        f"of ${hr.ISSUE_CAP_USD:.2f})"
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
        backbone=hr.BACKBONE,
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
    outcome = hr.classify_outcome(res)
    print(f"OUTCOME: {outcome}")
    if res["ok"]:
        print(render_results_table([res]))
        print("\nOK: trained, inferred, outputs finite.")
    else:
        for problem in res["problems"]:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        if outcome == "error":
            _fail("; ".join(res["problems"]))
        print(f"RECORDED: outcome {outcome} is a result of this issue, not a reason to change it.")
