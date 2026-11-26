"""Task #19: CPU-only Modal job that writes one MLflow run to a Volume, to pull back and open.

Run from the repo root (after ``uv run modal setup`` and the one-time ``uv run modal volume create
project1-mlflow``; the job never creates the Volume)::

    $env:PYTHONUTF8 = "1"        # Windows PowerShell, once per shell
    uv run modal run modal_jobs/mlflow_check.py

No GPU. The only Volume mounted is ``tracking.MLFLOW_VOLUME``; the data and weights Volumes are
neither mounted nor touched. One launch creates the experiment in ``tracking.RUNS_DIR`` and
``tracking.CHECK_DIR`` (idempotent), logs one run of kind ``check`` into ``CHECK_DIR`` through
``project1.tracking.track_run``, commits the Volume, and writes
``reports/mlflow_check/results/<run-id>.json``. The whole logic is ``project1.mlflow_check``; this
file is wiring.

Budget: the Modal timeout is ``mlflow_check.job_timeout()`` (cap / price), and the launcher
refuses to start when ``mlflow_check.launch_refusal`` says the total over all launches would pass
``mlflow_check.JOB_CAP_USD``. Before anything is billed, locally: the submodule is pinned and
unedited, ``configs/round0.yaml`` still matches ``configs/round0.sha256``, and git can report the
commit and the dirty flag.
"""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

from project1.analysis import mlflow_check as mc
from project1.analysis.dinomaly2_check import check_submodule
from project1.analysis.smoke_test import CPU_CORES, MEMORY_GIB, git_state, write_result
from project1.ops.tracking import CHECK_DIR, MLFLOW_MOUNT, MLFLOW_VOLUME, RUNS_DIR

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "round0.yaml"
HASH_PATH = REPO_ROOT / "configs" / "round0.sha256"
SPLIT_PATH = REPO_ROOT / "split.json"
RESULTS_PATH = REPO_ROOT / mc.RESULTS_DIR


def _fail(message: str) -> None:
    print(f"\nFAILED: {message}", file=sys.stderr)
    sys.exit(1)


app = modal.App("project1-mlflow-check")
volume = modal.Volume.from_name(MLFLOW_VOLUME)  # must exist: `modal volume create`

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(REPO_ROOT), extra_options="--no-dev")
    .add_local_python_source("project1")
    .add_local_file(CONFIG_PATH, mc.REMOTE_CONFIG)
    .add_local_file(SPLIT_PATH, mc.REMOTE_SPLIT)
)


@app.function(
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=mc.job_timeout(),
    image=image,
    volumes={MLFLOW_MOUNT: volume},
)
def check(params: dict) -> dict:
    """Log the check run on the Volume. Never raises: a failure comes back as ``problems``."""
    try:
        return mc.run_check(
            runs_dir=RUNS_DIR,
            check_dir=CHECK_DIR,
            config_path=mc.REMOTE_CONFIG,
            split_path=mc.REMOTE_SPLIT,
            run_id=params["run_id"],
            submodule_commit=params["submodule_commit"],
            git_commit=params["git_commit"],
            git_dirty=params["git_dirty"],
        )
    except Exception as exc:  # report, never crash silently
        return {
            "run_id": params["run_id"],
            "mlflow_run_id": None,
            "problems": [f"{type(exc).__name__}: {str(exc)[:500]}"],
        }
    finally:
        volume.commit()


@app.local_entrypoint()
def main() -> None:
    from project1.core.config import config_hash, load_config

    pin = check_submodule(REPO_ROOT)
    if not pin.ok:
        _fail(" ".join(pin.problems))
    chash = config_hash(load_config(CONFIG_PATH))
    if chash != HASH_PATH.read_text(encoding="utf-8").strip():
        _fail("configs/round0.yaml no longer matches configs/round0.sha256 (frozen config guard)")
    git_commit, git_dirty = git_state(REPO_ROOT)
    if git_commit is None or git_dirty is None:
        _fail("git cannot report the commit and the dirty flag; the run would be incomplete")
    refusal = mc.launch_refusal(RESULTS_PATH)
    if refusal:
        _fail(f"refused: {refusal}")

    run_id = mc.make_run_id(datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    print(
        f"{run_id}: CPU only, timeout {mc.job_timeout()} s (worst case "
        f"${mc.worst_case_usd():.4f}; cap ${mc.JOB_CAP_USD:.2f})"
    )
    params = {
        "run_id": run_id,
        "submodule_commit": pin.recorded,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    t0 = time.monotonic()
    remote, error = None, None
    try:
        remote = check.remote(params)
    except BaseException as exc:  # timeout, lost connection, Ctrl-C: still record the launch
        error = f"{type(exc).__name__}: {str(exc)[:300] or 'no message'}"
    wall = time.monotonic() - t0

    record = mc.build_record(
        run_id=run_id,
        remote=remote,
        error=error,
        wall_seconds=wall,
        config_sha256=chash,
        git_commit=git_commit,
        git_dirty=git_dirty,
    )
    path = write_result(RESULTS_PATH, record)
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    print(
        f"wall {wall:.1f} s = ${record['cost_usd_upper']:.4f} (upper bound: reserved CPU + memory, "
        f"Modal list prices; the Modal dashboard has the actual bill)"
    )
    print(mc.ledger_text(RESULTS_PATH, datetime.now(UTC).strftime("%Y-%m-%d")))
    if not record["ok"]:
        for problem in record["problems"]:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        _fail("the check run was not written")
    print("OK: the check run is on the Volume; pull and open it as in docs/mlflow-guide.md")
