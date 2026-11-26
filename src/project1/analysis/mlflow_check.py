"""Logic of the CPU-only MLflow check job (task #19); the Modal file is modal_jobs/mlflow_check.py.

The job proves that a run written through ``project1.tracking`` lands on the Volume
``tracking.MLFLOW_VOLUME`` and can be downloaded and opened. Everything that a CPU test can reach
is here: the timeout and the budget rule, the record of one launch, and the read of the local copy.

Budget rule (issue #19, Constraints): at most ``JOB_CAP_USD`` over **all** launches. The timeout
of one launch is ``min(TIMEOUT_CEILING_S, floor(SHARE_USD / price per second))``, so a launch that
hits it costs at most ``SHARE_USD``, and a launch is refused unless ``spent so far + its worst
case`` still fits under the cap (``smoke_test.can_launch``). The spent amount is the sum of the
upper-bound cost (``wall seconds x price``) of every result file, failed launches included.

Cost: the job reserves ``smoke_test.CPU_CORES`` cores and ``smoke_test.MEMORY_GIB`` GiB for its
whole wall time; the price per second is cores x core price + GiB x memory price (Modal list
prices of ``smoke_test``). The wall time is measured on the launching machine, so it includes
start-up and the upload of the result; it is an upper bound of the Modal bill.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

from project1.analysis.smoke_test import (
    CPU_CORES,
    CPU_USD_PER_CORE_SECOND,
    MEM_USD_PER_GIB_SECOND,
    MEMORY_GIB,
    can_launch,
    load_results,
    smoke_resolution,
    spent_so_far,
)
from project1.core.config import load_config
from project1.ops import tracking

JOB_CAP_USD = 0.50  # owner decision 2026-11-25 (comment on #55): total over all launches
PLANNED_LAUNCHES = 3
SHARE_USD = JOB_CAP_USD / PLANNED_LAUNCHES
TIMEOUT_CEILING_S = 300  # a file write needs seconds

CHECK_SEED = 0
CHECK_METRIC = "check"
CHECK_VALUE = 0.5  # fixtures: meaningless as results
CHECK_LOWER = 0.25
CHECK_UPPER = 0.75
RUN_ID_PREFIX = "mlflowcheck-"
REMOTE_CONFIG = "/opt/project1/round0.yaml"  # where the job image holds configs/round0.yaml
REMOTE_SPLIT = "/opt/project1/split.json"  # and split.json
RESULTS_DIR = "reports/mlflow_check/results"


def cpu_price_per_second() -> float:
    """USD per second of the reserved CPU cores and memory (no GPU)."""
    return CPU_CORES * CPU_USD_PER_CORE_SECOND + MEMORY_GIB * MEM_USD_PER_GIB_SECOND


def job_timeout() -> int:
    """Modal timeout in seconds: ``min(TIMEOUT_CEILING_S, floor(SHARE_USD / price))``.

    Raises ``ValueError`` when that is below 1 second (Modal cannot run such a job).
    """
    seconds = min(TIMEOUT_CEILING_S, int(SHARE_USD / cpu_price_per_second()))
    if seconds < 1:
        raise ValueError(f"a share of ${SHARE_USD} buys less than 1 second; cannot start the job")
    return seconds


def worst_case_usd() -> float:
    """Cost of one launch that runs until its timeout."""
    return job_timeout() * cpu_price_per_second()


def launch_refusal(results_dir: str | Path) -> str | None:
    """A reason not to launch (the cap would be passed), or ``None`` when a launch fits."""
    spent = spent_so_far(Path(results_dir))
    if can_launch(spent, worst_case_usd(), JOB_CAP_USD):
        return None
    return (
        f"spent so far ${spent:.4f} + worst case ${worst_case_usd():.4f} of one launch would pass "
        f"the cap of ${JOB_CAP_USD:.2f}; more needs the owner's approval, logged on #55"
    )


def make_run_id(utc_stamp: str) -> str:
    """``mlflowcheck-<UTC stamp>``; the stamp (``YYYYmmddTHHMMSSZ``) is made by the launcher."""
    return f"{RUN_ID_PREFIX}{utc_stamp}"


def run_check(
    *,
    runs_dir: str | Path,
    check_dir: str | Path,
    config_path: str | Path,
    split_path: str | Path,
    run_id: str,
    submodule_commit: str,
    git_commit: str,
    git_dirty: bool,
) -> dict:
    """What the container does: create both experiments, log one ``check`` run, return its ids.

    The job passes ``tracking.RUNS_DIR`` and ``tracking.CHECK_DIR``; a test passes temporary
    directories. The run goes through ``tracking.track_run`` (no GPU) at the smallest frozen
    resolution, with the fixture metric and bounds above.
    """
    config = load_config(config_path)
    tracking.create_experiment(runs_dir)
    tracking.create_experiment(check_dir)
    with tracking.track_run(
        tracking_path=check_dir,
        run_id=run_id,
        run_kind=tracking.KIND_CHECK,
        config=config,
        split_path=split_path,
        seed=CHECK_SEED,
        resolution=smoke_resolution(config.resolutions),
        submodule_commit=submodule_commit,
        git_commit=git_commit,
        git_dirty=git_dirty,
    ) as run:
        run.log_metric(CHECK_METRIC, CHECK_VALUE, lower=CHECK_LOWER, upper=CHECK_UPPER)
    return {"run_id": run_id, "mlflow_run_id": run.mlflow_run_id, "problems": []}


def build_record(
    *,
    run_id: str,
    remote: dict | None,
    error: str | None,
    wall_seconds: float,
    config_sha256: str,
    git_commit: str,
    git_dirty: bool,
) -> dict:
    """The record of one launch, written to ``<RESULTS_DIR>/<run_id>.json``.

    ``remote`` is what the container returned (``None`` when the call raised: ``error`` says why).
    ``cost_usd_upper`` is always set from the local wall time, so the budget counts the launch.
    """
    if remote is None:
        problems = [error or "the remote call did not return a result"]
    else:
        problems = list(remote.get("problems", []))
    return {
        "run_id": run_id,
        "ok": remote is not None and not problems,
        "problems": problems,
        "mlflow_run_id": (remote or {}).get("mlflow_run_id"),
        "wall_seconds": wall_seconds,
        "cost_usd_upper": wall_seconds * cpu_price_per_second(),
        "cpu_price_usd_per_second": cpu_price_per_second(),
        "timeout_seconds": job_timeout(),
        "config_sha256": config_sha256,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def ledger_text(results_dir: str | Path, date: str) -> str:
    """The row for the #55 ledger (same columns as the #17 and #18 rows), from the result files."""
    records = load_results(Path(results_dir))
    spent = spent_so_far(Path(results_dir))
    run_ids = ", ".join(r["run_id"] for r in records)
    return (
        "| Issue | Cap | Spent | Remaining | Date | Run-id |\n|---|---|---|---|---|---|\n"
        f"| #19 | ${JOB_CAP_USD:.2f} | ${spent:.4f} (upper bound, wall-clock) "
        f"| ${JOB_CAP_USD - spent:.4f} | {date} | {run_ids} |"
    )


def render_run(store_dir: str | Path, run_id: str) -> str:
    """Text of the ``check`` run ``run_id`` read from a (rebased) local store with the client.

    Lists the params, the metrics (the bounds are the separate ``_ci_*`` metrics) and the config
    artifact. Raises ``LookupError`` when the store has no complete run of that slot.
    """
    run = tracking.find_run(store_dir, run_id, tracking.KIND_CHECK, tracking.NO_AGGREGATION)
    if run is None:
        raise LookupError(f"{store_dir} has no complete {tracking.KIND_CHECK} run {run_id!r}")
    client, _ = tracking.open_store(store_dir)
    artifact = client.download_artifacts(run.info.run_id, tracking.CONFIG_ARTIFACT)
    config_text = Path(artifact).read_text(encoding="utf-8")
    lines = [f"run {run_id} (MLflow id {run.info.run_id}), status {run.info.status}", "tags:"]
    lines += [
        f"  {k} = {v}" for k, v in sorted(run.data.tags.items()) if not k.startswith("mlflow.")
    ]
    lines.append("params:")
    lines += [f"  {k} = {v}" for k, v in sorted(run.data.params.items())]
    lines.append("metrics:")
    lines += [f"  {k} = {v}" for k, v in sorted(run.data.metrics.items())]
    lines.append(
        f"artifact {tracking.CONFIG_ARTIFACT}: {len(config_text)} characters, opens as JSON"
    )
    json.loads(config_text)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m project1.mlflow_check <store_dir> <run_id>``: print the run read back."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: python -m project1.mlflow_check <store_dir> <run_id>", file=sys.stderr)
        return 2
    print(render_run(args[0], args[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
