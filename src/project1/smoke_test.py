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
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from project1.volume_counts import GPU_USD_PER_SECOND as T4_USD_PER_SECOND

# Modal list prices read from https://modal.com/pricing on 2026-11-25 (the page shows no
# effective date). USD per second.
GPU_USD_PER_SECOND: dict[str, float] = {
    "T4": T4_USD_PER_SECOND,  # 0.000164
    "L4": 0.000222,
    "A10": 0.000306,
    "L40S": 0.000542,
}
CPU_USD_PER_CORE_SECOND = 0.0000131  # physical core, as reserved by `cpu=`
MEM_USD_PER_GIB_SECOND = 0.00000222

# Owner cap for issue #17, counted against the $50 project cap.
ISSUE_CAP_USD = 3.00
# Container resources of the smoke job (reserved, hence billed for the whole job).
CPU_CORES = 4.0
MEMORY_GIB = 16
# A single job never runs longer than this, whatever the cap allows.
TIMEOUT_CEILING_S = 1500


def price_per_second(
    gpu: str, cpu_cores: float = CPU_CORES, memory_gib: float = MEMORY_GIB
) -> float:
    """GPU + reserved CPU + reserved memory, USD per second; ``KeyError`` for an unknown GPU."""
    return (
        GPU_USD_PER_SECOND[gpu]
        + cpu_cores * CPU_USD_PER_CORE_SECOND
        + memory_gib * MEM_USD_PER_GIB_SECOND
    )


def cost_usd(
    seconds: float, gpu: str, cpu_cores: float = CPU_CORES, memory_gib: float = MEMORY_GIB
) -> float:
    """Estimated Modal cost of ``seconds`` on ``gpu`` (GPU + CPU + memory lines)."""
    return seconds * price_per_second(gpu, cpu_cores, memory_gib)


def timeout_for(
    gpu: str,
    share_usd: float,
    ceiling_s: int = TIMEOUT_CEILING_S,
    cpu_cores: float = CPU_CORES,
    memory_gib: float = MEMORY_GIB,
) -> int:
    """Modal job timeout in seconds so that a job that hits it costs at most ``share_usd``.

    ``min(ceiling_s, floor(share_usd / price_per_second))``.
    """
    return min(ceiling_s, int(share_usd / price_per_second(gpu, cpu_cores, memory_gib)))


def can_launch(spent_usd: float, worst_case_usd: float, cap_usd: float = ISSUE_CAP_USD) -> bool:
    """True iff a job whose worst case is ``worst_case_usd`` still fits under ``cap_usd``."""
    return spent_usd + worst_case_usd <= cap_usd + 1e-12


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


def summarize_seconds(values: Sequence[float], skip: int = 0) -> dict[str, float | int]:
    """Mean/median/p90/min/max of ``values[skip:]`` (the first ``skip`` are warm-up).

    p90 is the nearest-rank value: the ``ceil(0.9 * n)``-th smallest. Raises ``ValueError`` when
    nothing is left after skipping.
    """
    kept = sorted(float(v) for v in values[skip:])
    if not kept:
        raise ValueError(f"no values left after skipping {skip} of {len(values)}")
    n = len(kept)
    return {
        "n": n,
        "mean": statistics.fmean(kept),
        "median": statistics.median(kept),
        "p90": kept[math.ceil(0.9 * n) - 1],
        "min": kept[0],
        "max": kept[-1],
    }


def all_finite(values: Sequence[float]) -> bool:
    """True iff every value is a finite number (no NaN, no +-inf). Empty -> True."""
    return all(math.isfinite(v) for v in values)


def make_run_id(utc_stamp: str, gpu: str, backbone: str) -> str:
    """Provisional run label ``smoke392-<UTC stamp>-<gpu>-<vit size>``.

    The project-wide ``run_id`` meaning is owned by task #48; a smoke test is not a baseline run.
    ``backbone`` is the repo's name, e.g. ``dinov2reg_vit_small_14`` -> ``small``.
    """
    parts = backbone.split("_")
    size = parts[-2] if len(parts) >= 2 else backbone
    return f"smoke392-{utc_stamp}-{gpu.lower()}-{size}"


def spent_so_far(results_dir: Path) -> float:
    """Sum of ``cost_usd_upper`` over the ``*.json`` result files in ``results_dir`` (0 if none).

    Uses the upper bound (wall-clock) so the budget check errs on the safe side.
    """
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        return 0.0
    total = 0.0
    for path in sorted(results_dir.glob("*.json")):
        total += float(json.loads(path.read_text(encoding="utf-8")).get("cost_usd_upper", 0.0))
    return total


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_results_table(results: Sequence[dict]) -> str:
    """Markdown table of the measured numbers, one row per **successful** result dict."""
    head = (
        "| run id | GPU | backbone | steps | s/step (median) | s/step (p90) | data wait s/step "
        "| peak VRAM train (alloc / reserved MiB) | inference s/img (warm, median) "
        "| peak VRAM infer (alloc MiB) | GPU-h | cost USD (in-container / wall) |"
    )
    lines = [head, "|" + "---|" * 12]
    for r in results:
        if not r.get("ok"):
            continue
        lines.append(
            "| {run_id} | {gpu} | {backbone} | {steps} | {med} | {p90} | {data} | {vt} | {inf} "
            "| {vi} | {gh} | {c1} / {c2} |".format(
                run_id=r["run_id"],
                gpu=r["gpu"],
                backbone=r["backbone"],
                steps=r["train"]["steps"],
                med=_fmt(r["train"]["step_seconds"]["median"]),
                p90=_fmt(r["train"]["step_seconds"]["p90"]),
                data=_fmt(r["train"]["data_wait_seconds"]["median"]),
                vt=f"{r['train']['peak_alloc_mib']:.0f} / {r['train']['peak_reserved_mib']:.0f}",
                inf=_fmt(r["inference"]["seconds_per_image"]["median"], 4),
                vi=f"{r['inference']['peak_alloc_mib']:.0f}",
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
    results = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args[0]).glob("*.json"))
    ]
    if not results:
        print(f"no result files in {args[0]}", file=sys.stderr)
        return 1
    print(render_results_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
