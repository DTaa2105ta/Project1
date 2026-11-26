"""Helpers for the 392 px Dinomaly2 smoke test (task #17). Standard library only (no torch).

The GPU job is ``modal_jobs/smoke_392.py``; the model code is ``project1.dinomaly2_adapter``.
This module holds what can be tested on a CPU: the cost and budget arithmetic, the choice of the
few dev images, timing summaries, and the Markdown tables of the report.

Cost convention (same as ``project1.volume_counts``): ``usd = seconds * price_per_second``, but here
the CPU and memory lines of the Modal bill are added, because a data-loading job reserves several
cores and they are not negligible next to a T4 (see :func:`cost_usd`).

Budget rule (issue #17, Constraints): this issue may spend at most ``ISSUE_CAP_USD``. Each job's
Modal timeout is derived from the cap (:func:`timeout_for`), and a new job is started only if its
worst case still fits under the cap (:func:`can_launch`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from project1.ops.cost import (  # noqa: F401 (moved to project1.ops, Refs #38; re-exported)
    CPU_CORES,
    CPU_USD_PER_CORE_SECOND,
    GPU_USD_PER_SECOND,
    ISSUE_CAP_USD,
    MEM_USD_PER_GIB_SECOND,
    MEMORY_GIB,
    MIB_PER_GIB,
    PRICE_SOURCE,
    TIMEOUT_CEILING_S,
    can_launch,
    cost_usd,
    gib,
    load_results,
    price_per_second,
    spent_so_far,
    timeout_for,
)
from project1.ops.git import (  # noqa: F401 (moved to project1.ops, Refs #38; re-exported)
    git_state,
)
from project1.ops.run_checks import (  # noqa: F401 (moved to project1.ops, Refs #38; re-exported)
    smoke_resolution,
    summarize_seconds,
)

# At most this many jobs are planned for the issue (T4/L4 x small/base); each gets an equal share
# of the cap for its timeout, so even that many jobs that all hit their timeout stay under the cap.
PLANNED_JOBS = 4
SHARE_USD = ISSUE_CAP_USD / PLANNED_JOBS


@dataclass(frozen=True)
class DevPick:
    """The dev images used for the inference pass, in dataset order."""

    ids: tuple[str, ...]
    per_group: int


def pick_dev_ids(samples: Sequence, per_group: int) -> DevPick:
    """First ``per_group`` images (by id) of every (class, label) group of ``samples``.

    ``samples`` are ``project1.data.Sample`` objects (any object with ``id``, ``class_name`` and
    ``label``). Deterministic and independent of any score: no image is chosen for how it looks.
    A group with fewer images contributes all it has. Groups are visited in sorted order.
    """
    if per_group < 1:
        raise ValueError(f"per_group must be >= 1, got {per_group}")
    groups: dict[tuple[str, int], list[str]] = {}
    for s in samples:
        groups.setdefault((s.class_name, s.label), []).append(s.id)
    ids: list[str] = []
    for key in sorted(groups):
        ids += sorted(groups[key])[:per_group]
    return DevPick(tuple(ids), per_group)


def all_finite(values: Sequence[float]) -> bool:
    """True iff every value is a finite number (no NaN, no +-inf). Empty -> True."""
    return all(math.isfinite(v) for v in values)


def make_run_id(utc_stamp: str, gpu: str, backbone: str, resolution: int) -> str:
    """Provisional run label ``smoke<resolution>-<UTC stamp>-<gpu>-<vit size>``.

    The project-wide ``run_id`` meaning is owned by task #48; a smoke test is not a baseline run.
    ``backbone`` is the repo's name, e.g. ``dinov2reg_vit_small_14`` -> ``small``.
    """
    parts = backbone.split("_")
    size = parts[-2] if len(parts) >= 2 else backbone
    return f"smoke{resolution}-{utc_stamp}-{gpu.lower()}-{size}"


def finalize_result(
    remote: dict | None,
    *,
    run_id: str,
    gpu: str,
    backbone: str,
    params: dict,
    config_sha256: str,
    submodule_commit: str | None,
    git_commit: str | None,
    git_dirty: bool | None,
    timeout_seconds: int,
    wall_seconds: float,
    error: str | None = None,
) -> dict:
    """The record written to ``results/<run_id>.json``, for a run that did or did not return.

    ``remote`` is what the GPU function returned (a failed check inside the job comes back with
    ``ok=False`` and ``problems``). ``remote=None`` means the call itself raised or was interrupted
    (a timeout, a lost connection, Ctrl-C): ``error`` then says why, ``ok`` is False, ``problems``
    holds that message, and every field only the container could measure (``seconds``,
    ``gpu_hours``, ``cost_usd_in_container``) is ``None``. The upper-bound cost is always set
    (``wall_seconds`` is measured locally), so the budget check counts the run.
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
        record["cost_usd_in_container"] = cost_usd(record["seconds"], gpu)
    record.update(
        {
            "run_id": run_id,
            "gpu": gpu,
            "backbone": backbone,
            "config_sha256": config_sha256,
            "submodule_commit": submodule_commit,
            "project_git_commit": git_commit,
            "project_git_dirty": git_dirty,
            "timeout_seconds": timeout_seconds,
            "wall_seconds": wall_seconds,
            "cost_usd_upper": cost_usd(wall_seconds, gpu),
            "mlflow": "not logged: MLflow wrapper (#19) is not done",
        }
    )
    return record


def write_result(results_dir: Path, record: dict) -> Path:
    """Write ``record`` as ``<results_dir>/<run_id>.json`` (UTF-8, LF, sorted keys); return it."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{record['run_id']}.json"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_results_table(results: Sequence[dict]) -> str:
    """Markdown table of the measured numbers, one row per **successful** result dict."""
    head = (
        "| run id | GPU | backbone | steps | s/step (median) | s/step (p90) | data wait s/step "
        "| peak VRAM train (alloc / reserved GiB) | inference s/img (warm, median) "
        "| peak VRAM infer (alloc GiB) | GPU-h | cost USD (in-container / wall) |"
    )
    lines = [head, "|" + "---|" * 12]
    for r in results:
        if not r.get("ok"):
            continue
        t = r["train"]
        lines.append(
            "| {run_id} | {gpu} | {backbone} | {steps} | {med} | {p90} | {data} | {vt} | {inf} "
            "| {vi} | {gh} | {c1} / {c2} |".format(
                run_id=r["run_id"],
                gpu=r["gpu"],
                backbone=r["backbone"],
                steps=t["steps"],
                med=_fmt(t["step_seconds"]["median"]),
                p90=_fmt(t["step_seconds"]["p90"]),
                data=_fmt(t["data_wait_seconds"]["median"]),
                vt=f"{gib(t['peak_alloc_mib']):.2f} / {gib(t['peak_reserved_mib']):.2f}",
                inf=_fmt(r["inference"]["seconds_per_image"]["median"], 4),
                vi=f"{gib(r['inference']['peak_alloc_mib']):.2f}",
                gh=f"{r['gpu_hours']:.4f}",
                c1=f"${r['cost_usd_in_container']:.3f}",
                c2=f"${r['cost_usd_upper']:.3f}",
            )
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m project1.smoke_test <results_dir>``: print the results table."""
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m project1.smoke_test <results_dir>", file=sys.stderr)
        return 2
    results = load_results(Path(args[0]))
    if not results:
        print(f"no result files in {args[0]}", file=sys.stderr)
        return 1
    print(render_results_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
