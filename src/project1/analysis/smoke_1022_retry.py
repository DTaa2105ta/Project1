"""Retest of the 1022 px smoke run with the expandable-segments allocator (task #77). No torch.

The GPU job is ``modal_jobs/smoke_1022_retry.py``. This module holds what can be tested on a CPU:
the parameters of the issue, the launch rules (:func:`launch_check`), the gate of the plan section
14 row of 2026-11-25 (:func:`gate`), and the generated report (:func:`render_report`, run as
``python -m project1.smoke_1022_retry <results_dir> <report.md>``).

The smoke recipe is that of #18 (``project1.smoke_highres``): backbone, batch size, seed, steps and
dev images are imported from there, not retyped. Only the allocator setting is new. The resolution
is never typed: it is the largest entry of ``resolutions`` in the frozen config, read by the caller.

Conventions: the median step time is the median over the steps after the warm-up steps the adapter
skips (``train.step_seconds.median``); the gate compares it with ``<``, so exactly
``GATE_MEDIAN_STEP_SECONDS`` is a FAIL. A missing or non-finite number is a FAIL, never a pass.
Output is UTF-8 with LF line endings, has no absolute path and no generation time.
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from project1.analysis import smoke_highres as hr
from project1.analysis import smoke_test as st
from project1.model.dinomaly2_adapter import BATCH_SIZE

# --- Parameters of issue #77 -------------------------------------------------------------------
ISSUE = 77
GPU = "L40S"
ALLOCATOR_ENV_VAR = "PYTORCH_CUDA_ALLOC_CONF"
ALLOCATOR = "expandable_segments:True"
ISSUE_CAP_USD = 1.00  # released from the reserve on #55; also the job budget of the one launch
GATE_MEDIAN_STEP_SECONDS = 1.98  # plan section 14, row of 2026-11-25; strict "<"
STEPS = hr.STEPS
SEED = hr.SEED
BACKBONE = hr.BACKBONE
MAX_LAUNCHES = 1

REFUSALS = ("wrong_seed", "wrong_resolution", "already_launched", "over_cap")

RESULTS_DIR_TEXT = "reports/smoke_1022_retry/results"
REPORT_PATH_TEXT = "reports/smoke_1022_retry/report.md"
PREVIOUS_RESULTS_DIR_TEXT = "reports/smoke_highres/results"
REGENERATE_COMMAND = (
    f"uv run python -m project1.smoke_1022_retry {RESULTS_DIR_TEXT} {REPORT_PATH_TEXT}"
)
NOT_AVAILABLE = "n/a"


def job_timeout() -> int:
    """Modal timeout in seconds: ``floor(ISSUE_CAP_USD / price per second of GPU)``."""
    return st.timeout_for(GPU, ISSUE_CAP_USD, ceiling_s=hr.TIMEOUT_CEILING_S)


def worst_case_usd() -> float:
    """Cost of the job if it runs until its timeout (GPU + reserved CPU + memory)."""
    return st.cost_usd(job_timeout(), GPU)


def target_resolution(resolutions: Sequence[int]) -> int:
    """The largest entry of the frozen ``resolutions``; ``ValueError`` for an empty list."""
    if not resolutions:
        raise ValueError("the frozen config lists no resolution")
    return int(max(resolutions))


def launch_check(
    *,
    resolution: int,
    seed: int,
    results: Sequence[dict],
    resolutions: Sequence[int],
    cap_usd: float = ISSUE_CAP_USD,
) -> list[str]:
    """The refusal ids of ``REFUSALS`` that apply; ``[]`` = go.

    - ``wrong_seed``: ``seed`` is not ``SEED``.
    - ``wrong_resolution``: ``resolution`` is not the largest frozen resolution.
    - ``already_launched``: ``MAX_LAUNCHES`` result records exist (any outcome; a FAIL is a result).
    - ``over_cap``: spent so far (``cost_usd_upper`` of every record) plus the worst case exceeds
      ``cap_usd`` (exactly at the cap is allowed).
    """
    found: set[str] = set()
    if seed != SEED:
        found.add("wrong_seed")
    if int(resolution) != target_resolution(resolutions):
        found.add("wrong_resolution")
    if len(results) >= MAX_LAUNCHES:
        found.add("already_launched")
    if not st.can_launch(hr.spent_usd(results), worst_case_usd(), cap_usd=cap_usd):
        found.add("over_cap")
    return [r for r in REFUSALS if r in found]


# =================================================================================================
# the gate
# =================================================================================================


@dataclass(frozen=True)
class Condition:
    name: str
    ok: bool
    detail: str


def _num(value: object) -> float | None:
    """``value`` as a finite float, else ``None`` (bool and non-numbers included)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def median_step_seconds(record: dict) -> float | None:
    train = record.get("train")
    summary = train.get("step_seconds") if isinstance(train, dict) else None
    return _num(summary.get("median")) if isinstance(summary, dict) else None


def gate(record: dict, *, steps: int = STEPS) -> list[Condition]:
    """The four conditions of the gate, in the order of the plan, for one result record.

    1. outcome ``ok`` (``hr.classify_outcome``) and ``steps`` training steps done;
    2. a loss for each of the ``steps`` steps, every one finite;
    3. inference outputs finite (``inference.outputs_all_finite`` is true);
    4. median step time ``< GATE_MEDIAN_STEP_SECONDS`` (strict).
    """
    train = record.get("train") if isinstance(record.get("train"), dict) else {}
    inference = record.get("inference") if isinstance(record.get("inference"), dict) else {}
    outcome = hr.classify_outcome(record)
    done = train.get("steps")
    ok_outcome = outcome == "ok" and done == steps
    losses = train.get("losses")
    n_losses = len(losses) if isinstance(losses, list) else 0
    finite_all = (
        isinstance(losses, list)
        and n_losses == steps
        and all(_num(v) is not None for v in losses)
        and train.get("loss_all_finite") is True
    )
    inference_ok = inference.get("outputs_all_finite") is True
    median = median_step_seconds(record)
    return [
        Condition(
            f"outcome ok over {steps} steps",
            ok_outcome,
            f"outcome `{outcome}`, {done if done is not None else NOT_AVAILABLE} steps done",
        ),
        Condition(
            "training loss finite at every step",
            finite_all,
            f"{n_losses} losses recorded, `loss_all_finite` = {train.get('loss_all_finite')}",
        ),
        Condition(
            "inference outputs finite",
            inference_ok,
            f"`outputs_all_finite` = {inference.get('outputs_all_finite')}",
        ),
        Condition(
            f"median step time < {GATE_MEDIAN_STEP_SECONDS} s",
            median is not None and median < GATE_MEDIAN_STEP_SECONDS,
            f"median {NOT_AVAILABLE if median is None else f'{median:.4f}'} s",
        ),
    ]


def allocator_applied(record: dict) -> bool:
    """True iff the value read inside the container is exactly ``ALLOCATOR``."""
    return record.get("allocator_env") == ALLOCATOR


def passed(record: dict, *, steps: int = STEPS) -> bool:
    """The verdict: all four gate conditions hold and the allocator was applied in the container
    (a run that did not get the setting says nothing about it)."""
    return allocator_applied(record) and all(c.ok for c in gate(record, steps=steps))


# =================================================================================================
# report
# =================================================================================================


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _mib_pair(alloc: object, reserved: object) -> str:
    a, r = _num(alloc), _num(reserved)
    if a is None or r is None:
        return NOT_AVAILABLE
    return f"{st.gib(a):.2f} / {st.gib(r):.2f}"


def peaks(record: dict) -> tuple[object, object]:
    """Peak allocated and reserved MiB of the training phase: from ``train``, or from
    ``train_oom`` when training ran out of memory; ``(None, None)`` when neither exists."""
    for key in ("train", "train_oom"):
        block = record.get(key)
        if isinstance(block, dict) and "peak_alloc_mib" in block:
            return block.get("peak_alloc_mib"), block.get("peak_reserved_mib")
    return None, None


def _usd(value: object) -> str:
    v = _num(value)
    return NOT_AVAILABLE if v is None else f"${v:.3f}"


def _f(value: object, digits: int) -> str:
    v = _num(value)
    return NOT_AVAILABLE if v is None else f"{v:.{digits}f}"


def ledger_date(results: Sequence[dict]) -> str:
    """``YYYY-MM-DD`` of the latest run id's UTC stamp (a datum of the results)."""
    stamps = [m.group(1) for r in results if (m := re.search(r"-(\d{8})T", str(r.get("run_id"))))]
    if not stamps:
        return "YYYY-MM-DD"
    s = max(stamps)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def ledger_row_text(results: Sequence[dict]) -> list[str]:
    """The ledger row for #55, posted as a comment on #77: a one-row table plus a note."""
    upper = hr.spent_usd(results)
    inside = sum(
        float(r["cost_usd_in_container"]) for r in results if r.get("cost_usd_in_container")
    )
    ids = ", ".join(str(r["run_id"]) for r in results)
    verdicts = ", ".join(f"{r['run_id']}: {'PASS' if passed(r) else 'FAIL'}" for r in results)
    return [
        f"Ledger row for #{ISSUE} (for #55; the table there is the owner's to edit):",
        "",
        "| Issue | Cap | Spent | Remaining | Date | Run-id |",
        "|---|---|---|---|---|---|",
        f"| #{ISSUE} | ${ISSUE_CAP_USD:.2f} | ${upper:.2f} (upper bound, wall-clock; "
        f"${inside:.2f} in-container) | ${ISSUE_CAP_USD - upper:.2f} | "
        f"{ledger_date(results)} | {ids} |",
        "",
        f"{len(results)} launch(es); gate: {verdicts}. Estimated from Modal list prices (GPU + "
        "reserved CPU/memory); the Modal dashboard has the actual bill.",
    ]


def _consequence(ok: bool) -> str:
    if ok:
        return (
            "**PASS.** Plan section 14 (2026-11-25): the same allocator setting "
            f"(`{ALLOCATOR_ENV_VAR}={ALLOCATOR}`) applies to training and inference at all three "
            "resolutions."
        )
    return (
        "**FAIL.** Plan section 14 (2026-11-25): stop. The owner decides step 2 (memory-efficient "
        "attention via xFormers at all three resolutions, before #20) or step 3 (change or drop "
        "1022 px, with a new section 14 row). No batch-size change for 1022 px only."
    )


def render_report(
    results: Sequence[dict], previous: Sequence[dict], *, resolutions: Sequence[int]
) -> str:
    """The whole report as one string (LF line endings, ends with a newline).

    ``results`` are the records of this issue (the first one is the launch the gate applies to);
    ``previous`` are the #18 records, read only, for the one comparison row.
    """
    if not results:
        raise ValueError("no result record: nothing to report")
    r = results[0]
    resolution = target_resolution(resolutions)
    conditions = gate(r)
    ok = passed(r)
    alloc, reserved = peaks(r)
    inf = r.get("inference") if isinstance(r.get("inference"), dict) else {}
    train = r.get("train") if isinstance(r.get("train"), dict) else {}
    steps_summary = train.get("step_seconds") if isinstance(train.get("step_seconds"), dict) else {}
    infer_summary = (
        inf.get("seconds_per_image") if isinstance(inf.get("seconds_per_image"), dict) else {}
    )
    lines = [
        f"# Retest of 1022 px with the expandable-segments allocator (task #{ISSUE})",
        "",
        f"<!-- Generated by `{REGENERATE_COMMAND}`; do not edit by hand. -->",
        "",
        "Labels: [M] our measurement, [P] plan section 14 or a repo statement, [A] assumption. "
        "No checkpoint was saved, no metric was computed, and the holdout was not opened "
        f"(`holdout_log_exists` = {r.get('holdout_log_exists')}). Every number below is produced "
        f"by `{REGENERATE_COMMAND}` from `{RESULTS_DIR_TEXT}/` and, for the comparison row, "
        f"`{PREVIOUS_RESULTS_DIR_TEXT}/` (read only).",
        "",
        "## Parameters",
        "",
        *_table(
            ["Parameter", "Value", "Source"],
            [
                ["GPU", GPU, f"issue #{ISSUE}"],
                [
                    "Resolution",
                    f"{resolution} px",
                    "largest entry of `resolutions` in `configs/round0.yaml`",
                ],
                ["Backbone", f"`{BACKBONE}`", "`project1.smoke_highres.BACKBONE` (as #18)"],
                ["Batch size", BATCH_SIZE, "`dinomaly2_adapter.BATCH_SIZE` (as #18)"],
                ["Steps", STEPS, "`project1.smoke_highres.STEPS` (as #18)"],
                ["Seed", SEED, "job argument `--seed`; `project1.smoke_highres.SEED` (as #18)"],
                [
                    "Allocator",
                    f"`{ALLOCATOR_ENV_VAR}={ALLOCATOR}`",
                    f"issue #{ISSUE}, set in the container environment",
                ],
                ["Cap", f"${ISSUE_CAP_USD:.2f}", "released from the reserve on #55; one launch"],
                [
                    "Job timeout",
                    f"{job_timeout()} s (worst case ${worst_case_usd():.3f})",
                    "`floor(cap / price per second)`, `project1.smoke_test` prices",
                ],
                [
                    "Gate",
                    f"median step time < {GATE_MEDIAN_STEP_SECONDS} s",
                    "plan section 14, 2026-11-25",
                ],
            ],
        ),
        "",
        "## Gate",
        "",
        *_table(
            ["Condition", "Measured [M]", "Result"],
            [[c.name, c.detail, "PASS" if c.ok else "FAIL"] for c in conditions]
            + [
                [
                    "allocator applied in the container (setup check)",
                    f"`{ALLOCATOR_ENV_VAR}` read in the container: `{r.get('allocator_env')}`",
                    "PASS" if allocator_applied(r) else "FAIL",
                ]
            ],
        ),
        "",
        f"Gate verdict: **{'PASS' if ok else 'FAIL'}** "
        f"({sum(c.ok for c in conditions)} of {len(conditions)} conditions hold"
        f"{'' if allocator_applied(r) else '; the allocator setting was not seen in the container'}"
        ").",
        "",
        _consequence(ok),
        "",
        "## Measurements [M]",
        "",
        *_table(
            ["Item", "Value"],
            [
                ["Run id", r.get("run_id")],
                ["Outcome (`project1.smoke_highres.classify_outcome`)", hr.classify_outcome(r)],
                [f"`{ALLOCATOR_ENV_VAR}` read in the container", f"`{r.get('allocator_env')}`"],
                [
                    "Allocator backend (`torch.cuda.get_allocator_backend()`)",
                    f"`{r.get('allocator_backend')}`",
                ],
                [
                    "GPU total memory (GiB)",
                    _f(None if r.get("gpu_total_mib") is None else st.gib(r["gpu_total_mib"]), 2),
                ],
                ["Peak VRAM, training (allocated / reserved GiB)", _mib_pair(alloc, reserved)],
                [
                    "Peak VRAM, inference (allocated / reserved GiB)",
                    _mib_pair(inf.get("peak_alloc_mib"), inf.get("peak_reserved_mib")),
                ],
                [
                    "Steps done / requested",
                    f"{train.get('steps', NOT_AVAILABLE)} / {train.get('steps_requested', STEPS)}",
                ],
                ["Step time, median (s)", _f(steps_summary.get("median"), 4)],
                ["Step time, p90 (s)", _f(steps_summary.get("p90"), 4)],
                ["Inference, median (s/image, warm)", _f(infer_summary.get("median"), 4)],
                ["In-container seconds", _f(r.get("seconds"), 1)],
                ["GPU-hours", _f(r.get("gpu_hours"), 4)],
                ["Cost, in-container (USD)", _usd(r.get("cost_usd_in_container"))],
                ["Cost, wall-clock upper bound (USD)", _usd(r.get("cost_usd_upper"))],
                [
                    "Problems",
                    "; ".join(str(p)[:200].replace("|", "/") for p in r.get("problems") or [])
                    or "none",
                ],
            ],
        ),
        "",
    ]
    before = hr.attempts_of(previous, resolution, GPU)
    lines += ["## Comparison with #18 (same recipe, no allocator setting)", ""]
    if before:
        p = before[-1]
        p_alloc, p_res = peaks(p)
        lines += _table(
            [
                "Run",
                "Allocator",
                "Outcome",
                "Peak VRAM training (allocated / reserved GiB)",
                "Median step (s)",
            ],
            [
                [
                    p.get("run_id"),
                    "default (not set)",
                    hr.classify_outcome(p),
                    _mib_pair(p_alloc, p_res),
                    _f(median_step_seconds(p), 4),
                ],
                [
                    r.get("run_id"),
                    f"`{ALLOCATOR}`",
                    hr.classify_outcome(r),
                    _mib_pair(alloc, reserved),
                    _f(median_step_seconds(r), 4),
                ],
            ],
        )
    else:
        lines.append(
            f"No #18 record for ({resolution} px, {GPU}) in `{PREVIOUS_RESULTS_DIR_TEXT}/`."
        )
    lines += [
        "",
        "## Differences",
        "",
        *_table(
            ["Item", "#18", f"#{ISSUE}"],
            [
                [
                    "Allocator environment variable",
                    "not set (PyTorch default)",
                    f"`{ALLOCATOR_ENV_VAR}={ALLOCATOR}`",
                ],
                [
                    "Everything else (recipe, batch size, backbone, seed, steps, dev images)",
                    "as listed",
                    "unchanged",
                ],
            ],
        ),
        "",
        "## Reproduce",
        "",
        f"- Regenerate this report: `{REGENERATE_COMMAND}`",
        f"- The launch is `uv run modal run --detach modal_jobs/smoke_1022_retry.py --seed {SEED}` "
        "(exactly one launch; the job refuses a second one).",
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """``<results_dir> <report.md>``: write the report, print the ledger text."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print(
            "usage: python -m project1.smoke_1022_retry <results_dir> <report.md>", file=sys.stderr
        )
        return 2
    from project1.core.config import load_config  # needs pydantic/PyYAML; kept out of module import

    repo_root = Path(__file__).resolve().parents[3]
    resolutions = list(load_config(repo_root / "configs" / "round0.yaml").resolutions)
    results = st.load_results(Path(args[0]))
    if not results:
        print(f"no result files in {args[0]}", file=sys.stderr)
        return 1
    previous = st.load_results(repo_root / PREVIOUS_RESULTS_DIR_TEXT)
    out = Path(args[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(render_report(results, previous, resolutions=resolutions))
    sys.stdout.buffer.write(("\n".join(ledger_row_text(results)) + "\n").encode("utf-8"))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
