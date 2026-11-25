"""Task #14: "hello GPU" job. Prints the GPU name and the file counts on the Modal Volume.

Run from the repo root (after ``uv run modal setup``; see docs/modal-guide.md)::

    uv run modal run modal_jobs/hello_gpu.py

Compares the Volume counts with the local ``HSS-IAD/`` counts and exits 1 on any mismatch, on a
missing Volume, or on missing data. The Volume name can be overridden with ``HSSIAD_VOLUME`` (used
to demonstrate the failure message). No credentials live here; the token is in ``~/.modal.toml``.

The directory is ``modal_jobs/`` (not ``modal/``) so it can never shadow the ``modal`` package.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import modal

from project1.volume_counts import (
    CLASSES,
    GPU_NAME,
    GPU_USD_PER_SECOND,
    JOB_CAP_USD,
    JOB_TIMEOUT_S,
    compare_counts,
    count_tree,
    estimate_cost,
    render_table,
    sha256_file,
)

VOLUME_NAME = os.environ.get("HSSIAD_VOLUME", "hssiad-casting")
MOUNT = "/data"

app = modal.App("project1-hello-gpu")
volume = modal.Volume.from_name(VOLUME_NAME)  # must already exist: no create_if_missing
image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("project1")


@app.function(gpu=GPU_NAME, timeout=JOB_TIMEOUT_S, image=image, volumes={MOUNT: volume})
def hello_gpu() -> dict:
    """Runs on the GPU container. Never raises on missing data: returns ``problems`` instead."""
    import subprocess

    t0 = time.monotonic()
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    gpu_name = gpu.stdout.strip() or f"UNKNOWN (nvidia-smi failed: {gpu.stderr.strip()})"
    volume.reload()
    root = Path(MOUNT)
    counts = count_tree(root)
    problems = [f"{c}/ is missing or empty on the Volume" for c in CLASSES if not counts[c]]
    split = root / "split.json"
    split_sha = sha256_file(split) if split.is_file() else None
    if split_sha is None:
        problems.append("split.json is missing on the Volume")
    return {
        "gpu": gpu_name,
        "counts": counts,
        "split_sha256": split_sha,
        "problems": problems,
        "seconds": time.monotonic() - t0,
    }


def _fail(message: str) -> None:
    print(f"\nFAILED: {message}", file=sys.stderr)
    sys.exit(1)


@app.local_entrypoint()
def main(data: str = "HSS-IAD", split: str = "split.json") -> None:
    try:
        volume.hydrate()
    except modal.exception.NotFoundError:
        _fail(
            f"Modal Volume '{VOLUME_NAME}' does not exist in this workspace. Check the name "
            "(`uv run modal volume list`) or create it (docs/modal-guide.md, step 4)."
        )
    except modal.exception.Error as e:
        _fail(f"could not reach Modal ({type(e).__name__}: {e}). Run `uv run modal token info`.")

    local = count_tree(Path(data))
    if not any(local.values()):
        _fail(f"no Casting_class* files under local '{data}/'; run from the repo root.")

    t0 = time.monotonic()
    res = hello_gpu.remote()
    wall = time.monotonic() - t0

    print(f"GPU on Modal: {res['gpu']}")
    print(f"Volume: {VOLUME_NAME} (workspace from `modal profile current`)\n")
    rows = compare_counts(local, res["counts"])
    print(render_table(rows))

    local_split = sha256_file(Path(split)) if Path(split).is_file() else None
    split_ok = local_split is not None and local_split == res["split_sha256"]
    print(f"\nsplit.json sha256 local : {local_split}")
    print(f"split.json sha256 volume: {res['split_sha256']}  ->  {'match' if split_ok else 'NO'}")

    # In-container time is a lower bound of what Modal bills; wall time (includes cold start and
    # transfer) is a conservative upper bound. Report both.
    for label, secs in (("in-container", res["seconds"]), ("wall-clock", wall)):
        est = estimate_cost(secs)
        print(
            f"cost estimate ({label}): {est['seconds']:.1f} s = {est['gpu_hours']:.5f} GPU-h "
            f"= ${est['usd']:.5f} ({GPU_NAME} at ${GPU_USD_PER_SECOND}/s; cap ${JOB_CAP_USD})"
        )

    bad = [p for p in res["problems"]] + [
        f"{r['class']}/{r['subdir']}: local {r['local']} != volume {r['remote']}"
        for r in rows
        if not r["ok"]
    ]
    if local_split is not None and not split_ok:
        bad.append("split.json on the Volume differs from the local one; re-upload it")
    if bad:
        _fail("; ".join(bad) + ". Re-run the upload with --force (docs/modal-guide.md, step 6).")
    print("\nOK: Volume matches the local data.")
