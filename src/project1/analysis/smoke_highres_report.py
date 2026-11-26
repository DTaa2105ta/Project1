"""Generate ``reports/smoke_highres/report.md`` from the result files of task #18, and the cost estimate.

Three commands (the first two are the ones the issue pins)::

    uv run python -m project1.smoke_highres_report --estimate
    uv run python -m project1.smoke_highres_report reports/smoke_highres/results reports/smoke_highres/report.md

``--estimate`` prints the [H] cost estimate that is posted on issue #18 before the first job; the
second form writes the whole report from the ``*.json`` result files written by
``modal_jobs/smoke_highres.py`` and prints the ledger row text for issue #55. Every number, table
and data-dependent sentence is computed here from those files, the Parameters of
``project1.smoke_highres`` and the #17 result files (read only). What cannot be computed is marked
[H] (hypothesis) and kept apart from [M] (measured); [P] is a statement of the Dinomaly2 repo or
paper with its source; [A] is an assumption.

The frozen resolutions come from the frozen config, read by :func:`main` (the only place that
imports ``project1.config``, which needs pydantic and PyYAML). Output is UTF-8 with LF line
endings, has no absolute path and no generation time, and is byte-identical across runs.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from project1.analysis import smoke_highres as hr
from project1.analysis import smoke_test as st
from project1.analysis.smoke_report import (
    CAP_OTHERS_USD,
    CAP_SMALLEST_USD,
    ROUND0_STEPS,
    SMOKE_GPU,
    UPSTREAM_HARDWARE,
    cost_per_step,
    latest_by_key,
    project_cost,
    tokens_per_image,
)
from project1.core.data import PATCH
from project1.model.dinomaly2_adapter import BATCH_SIZE, DEVIATIONS

# --- commands and locations (printed in the report; relative paths only) ---------------------
RESULTS_DIR_TEXT = "reports/smoke_highres/results"
REPORT_PATH_TEXT = "reports/smoke_highres/report.md"
BASELINE_RESULTS_DIR_TEXT = "reports/smoke_392/results"
REGENERATE_COMMAND = (
    f"uv run python -m project1.smoke_highres_report {RESULTS_DIR_TEXT} {REPORT_PATH_TEXT}"
)
ESTIMATE_COMMAND = "uv run python -m project1.smoke_highres_report --estimate"
DRAFT_DATE_CELL = "YYYY-MM-DD"  # no wall-clock time in generated files
ESTIMATE_HEADER = "[H] cost estimate before any job"
NO_POINT_ESTIMATE = "no point estimate: no {gpu} measurement exists"
NOT_AVAILABLE = "n/a"
OWNER_DECISION_FIELD = "[H] Owner decision:"

# The encoder is built for this input size upstream (`models/vit_encoder.py:64`, `:85`).
UPSTREAM_ENCODER_IMG_SIZE = 518


# =================================================================================================
# formatting helpers
# =================================================================================================


def _usd(value: float, digits: int = 3) -> str:
    return f"${value:.{digits}f}"


def _gib(mib: float) -> str:
    return f"{st.gib(mib):.2f}"


def _one_line(text: object, limit: int = 240) -> str:
    """One line for a Markdown table cell: whitespace collapsed, ``|`` replaced, length limited."""
    flat = re.sub(r"\s+", " ", str(text)).strip().replace("|", "/")
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _vn(value: float, digits: int) -> str:
    """Number with a decimal comma (the plan is written in Vietnamese)."""
    return f"{value:.{digits}f}".replace(".", ",")


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _get(record: dict, *path: str):
    """``record[path[0]][path[1]]...``; ``None`` when any step is absent."""
    value: object = record
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _short(value: object) -> str:
    text = str(value)
    return text[:12] + "..." if re.fullmatch(r"[0-9a-f]{40,64}", text) else text


# =================================================================================================
# selection of runs
# =================================================================================================


def baseline_run(baseline_results: Sequence[dict], resolutions: Sequence[int]) -> dict | None:
    """The #17 run of the 392 row: the latest ``ok`` run (by run id) of ``hr.BACKBONE`` on
    ``SMOKE_GPU`` at the smallest frozen resolution; ``None`` when there is none."""
    run = latest_by_key(baseline_results).get((SMOKE_GPU, hr.BACKBONE))
    if run is None or hr.resolution_of(run) != min(resolutions):
        return None
    return run


def _ordered(results: Sequence[dict], resolutions: Sequence[int]) -> list[dict]:
    """Result records in job order (``hr.jobs``), then by run id; records of no job come last."""
    plan = hr.jobs(resolutions)

    def key(r: dict) -> tuple[int, str]:
        job = hr.job_of(r)
        return (plan.index(job) if job in plan else len(plan), str(r.get("run_id")))

    return sorted(results, key=key)


def _attempt(r: dict, results: Sequence[dict]) -> int:
    """``params.attempt``, or the rank of the run among the files of its job when absent."""
    recorded = _get(r, "params", "attempt")
    if recorded is not None:
        return int(recorded)
    job = hr.job_of(r)
    same = hr.attempts_of(results, *job) if job else [r]
    return same.index(r) + 1


def _final(results: Sequence[dict], job: hr.Job) -> dict | None:
    """The latest attempt of a job, or ``None`` when it has no result file."""
    found = hr.attempts_of(results, *job)
    return found[-1] if found else None


def _outcome_of(results: Sequence[dict], job: hr.Job) -> str:
    final = _final(results, job)
    return "no result" if final is None else hr.classify_outcome(final)


def _ok_run(results: Sequence[dict], job: hr.Job) -> dict | None:
    final = _final(results, job)
    return final if final is not None and hr.classify_outcome(final) == "ok" else None


def _step(r: dict) -> float:
    return r["train"]["step_seconds"]["median"]


# =================================================================================================
# the estimate (posted on the issue before any job)
# =================================================================================================


def projected_training(base: dict, resolution: int, gpu: str) -> dict:
    """[H] ``hr.STEPS`` training steps at ``resolution``, from the median step time of ``base``,
    linear in the number of patch tokens (``smoke_report.project_cost``)."""
    return project_cost(
        base_step_seconds=_step(base),
        base_tokens=tokens_per_image(hr.resolution_of(base), PATCH),
        tokens=tokens_per_image(resolution, PATCH),
        steps=hr.STEPS,
        gpu=gpu,
    )


def render_estimate(baseline_results: Sequence[dict], resolutions: Sequence[int]) -> str:
    """The [H] cost estimate (LF, ends with a newline); its first line is ``ESTIMATE_HEADER``."""
    plan = hr.jobs(resolutions)
    lines = [
        ESTIMATE_HEADER,
        "",
        f"Generated by `{ESTIMATE_COMMAND}` from the Parameters of issue #18 and the #17 result "
        f"files in `{BASELINE_RESULTS_DIR_TEXT}/`; nothing is measured at the larger resolutions "
        "yet. [H] = hypothesis.",
        "",
        f"- Prices: {st.PRICE_SOURCE}; GPU + {st.CPU_CORES:g} reserved CPU cores + "
        f"{st.MEMORY_GIB} GiB reserved memory.",
        f"- Budget of one job (its timeout): {_usd(hr.JOB_BUDGET_USD, 2)}; cap of the issue: "
        f"{_usd(hr.ISSUE_CAP_USD, 2)}.",
        "",
    ]
    rows = []
    total = 0.0
    for i, (res, gpu) in enumerate(plan, start=1):
        worst = hr.worst_case_usd(gpu)
        total += worst
        base = None
        latest = latest_by_key(baseline_results).get((gpu, hr.BACKBONE))
        if latest is not None and hr.resolution_of(latest) == min(resolutions):
            base = latest
        if base is None:
            projection = NO_POINT_ESTIMATE.format(gpu=gpu)
        else:
            p = projected_training(base, res, gpu)
            projection = (
                f"[H] {p['step_seconds']:.3f} s/step, {p['seconds']:.0f} s for {hr.STEPS} steps, "
                f"{_usd(p['usd'], 3)}"
            )
        rows.append(
            (
                i,
                res,
                gpu,
                tokens_per_image(res, PATCH),
                hr.job_timeout(gpu),
                _usd(worst, 3),
                projection,
            )
        )
    lines += _table(
        [
            "order",
            "resolution (px)",
            "GPU",
            "patch tokens",
            "Modal timeout (s)",
            "worst case (USD)",
            f"projected training cost, {hr.STEPS} steps",
        ],
        rows,
    )
    lines.append("")
    verdict = (
        f"within the cap (margin {_usd(hr.ISSUE_CAP_USD - total, 3)})"
        if total <= hr.ISSUE_CAP_USD
        else f"**EXCEEDS the cap** (by {_usd(total - hr.ISSUE_CAP_USD, 3)})"
    )
    lines.append(
        f"Sum of the {len(plan)} worst cases (every job runs to its timeout): {_usd(total, 3)} "
        f"against the cap of {_usd(hr.ISSUE_CAP_USD, 2)}: {verdict}."
    )
    base = baseline_run(baseline_results, resolutions)
    lines.append("")
    if base is None:
        lines.append(
            f"No projection: there is no `ok` #17 run of `{hr.BACKBONE}` on {SMOKE_GPU} at the "
            "smallest frozen resolution."
        )
    else:
        lines.append(
            f"Projection basis [H]: the median step time of `{base['run_id']}` "
            f"({_step(base):.3f} s at {hr.resolution_of(base)} px on {base['gpu']}), scaled by the "
            "number of patch tokens (`smoke_report.project_cost`). It assumes step time linear in "
            "tokens, although encoder self-attention is quadratic in them, so the real time is "
            "probably higher; model loading, the image pull and inference are not included."
        )
    return "\n".join(lines).rstrip("\n") + "\n"


# =================================================================================================
# report sections
# =================================================================================================


def _section_parameters(resolutions: Sequence[int]) -> list[str]:
    plan = hr.jobs(resolutions)
    rows = [
        ("Issue GPU cap (USD)", f"{hr.ISSUE_CAP_USD:.2f}", "owner decision 2026-11-25 (4); #55"),
        ("Budget of one job (USD)", f"{hr.JOB_BUDGET_USD:.2f}", "owner decision 2026-11-25 (4)"),
        (
            "Timeout rule",
            "floor(budget / price per second) s",
            f"`smoke_test.timeout_for`, ceiling {hr.TIMEOUT_CEILING_S} s [A]",
        ),
    ]
    for gpu in hr.GPUS:
        rows.append(
            (
                f"Timeout / price per second, {gpu}",
                f"{hr.job_timeout(gpu)} s / {_usd(st.price_per_second(gpu), 8)}",
                f"GPU {st.GPU_USD_PER_SECOND[gpu]} + CPU + memory USD/s; {st.PRICE_SOURCE}",
            )
        )
    rows += [
        ("CPU price (USD per core-second)", f"{st.CPU_USD_PER_CORE_SECOND}", st.PRICE_SOURCE),
        ("Memory price (USD per GiB-second)", f"{st.MEM_USD_PER_GIB_SECOND}", st.PRICE_SOURCE),
        ("Reserved CPU cores / memory (GiB)", f"{st.CPU_CORES:g} / {st.MEMORY_GIB}", "as #17"),
        ("GPUs", ", ".join(hr.GPUS), "owner decision 2026-11-25 (2)"),
        (
            "Jobs, in order",
            ", ".join(f"({res} px, {gpu})" for res, gpu in plan),
            "frozen `resolutions` except the smallest; owner decision 2026-11-25 (2)",
        ),
        ("Training steps", str(hr.STEPS), "owner decision 2026-11-25 (1)"),
        ("Batch size", str(BATCH_SIZE), "`dinomaly2_adapter.BATCH_SIZE`"),
        ("Training seed", str(hr.SEED), "owner decision 2026-11-25 (1); job argument `--seed`"),
        ("Backbone", f"`{hr.BACKBONE}`", "owner decision 2026-11-25 (1)"),
        ("Dev images per (class, label)", str(hr.PER_GROUP), "owner decision 2026-11-25 (1)"),
        ("Data loader workers", str(hr.NUM_WORKERS), "as the #17 job"),
        ("Patch size", str(PATCH), "`project1.data.PATCH`"),
        ("Attempts per job", f"at most {hr.MAX_ATTEMPTS}", "owner decision 2026-11-25 (4)"),
        ("Round-0 steps", str(ROUND0_STEPS), "`smoke_report.ROUND0_STEPS` (owner decision D2)"),
        ("Cap of #20, smallest resolution (USD)", f"{CAP_SMALLEST_USD:.2f}", "ledger in issue #55"),
        ("Cap of #23, other resolutions (USD)", f"{CAP_OTHERS_USD:.2f}", "ledger in issue #55"),
    ]
    lines = ["## Parameters", ""]
    lines += _table(["parameter", "value", "source"], rows)
    lines.append("")
    return lines


def _vram_cell(r: dict) -> str:
    oom = r.get("train_oom")
    if oom:
        return f"{_gib(oom['peak_alloc_mib'])} / {_gib(oom['peak_reserved_mib'])} at failure"
    train = r.get("train")
    if train:
        return f"{_gib(train['peak_alloc_mib'])} / {_gib(train['peak_reserved_mib'])}"
    return NOT_AVAILABLE


def _table_row(r: dict, attempt: str, outcome: str, tag: str = "") -> tuple:
    step = _get(r, "train", "step_seconds", "median")
    infer = _get(r, "inference", "seconds_per_image", "median")
    in_container = r.get("cost_usd_in_container")
    wall = r.get("cost_usd_upper")
    res = hr.resolution_of(r)
    return (
        res,
        tokens_per_image(res, PATCH),
        r["gpu"],
        attempt,
        outcome,
        _vram_cell(r),
        NOT_AVAILABLE if step is None else f"{step:.3f}",
        NOT_AVAILABLE if infer is None else f"{infer:.4f}",
        f"{NOT_AVAILABLE if in_container is None else _usd(in_container)} / "
        f"{NOT_AVAILABLE if wall is None else _usd(wall)}",
        f"{r['run_id']}{tag}",
    )


def ledger_date(results: Sequence[dict]) -> str:
    """``YYYY-MM-DD`` of the latest run id's UTC stamp (a datum of the results, not the time of
    generation); ``DRAFT_DATE_CELL`` when no run id carries one."""
    stamps = [m.group(1) for r in results if (m := re.search(r"-(\d{8})T", str(r.get("run_id"))))]
    if not stamps:
        return DRAFT_DATE_CELL
    s = max(stamps)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def ledger_row_text(results: Sequence[dict], resolutions: Sequence[int]) -> list[str]:
    """The comment for issue #55 in the format of the #17 comment: a one-row table plus a note."""
    ordered = _ordered(results, resolutions)
    upper = hr.spent_usd(results)
    known = [r for r in results if r.get("cost_usd_in_container") is not None]
    in_container = sum(r["cost_usd_in_container"] for r in known)
    ids = ", ".join(r["run_id"] for r in ordered)
    outcomes = ", ".join(f"{r['run_id']}: {hr.classify_outcome(r)}" for r in ordered)
    return [
        "Ledger row for #18 (posted as a comment; the table above is the owner's to edit):",
        "",
        "| Issue | Cap | Spent | Remaining | Date | Run-id |",
        "|---|---|---|---|---|---|",
        f"| #18 | ${hr.ISSUE_CAP_USD:.0f} | ${upper:.2f} (upper bound, wall-clock; "
        f"${in_container:.2f} in-container) | ${hr.ISSUE_CAP_USD - upper:.2f} | "
        f"{ledger_date(results)} | {ids} |",
        "",
        f"{len(results)} job file(s); outcomes: {outcomes}. Estimated from Modal list prices "
        "(GPU + reserved CPU/memory); the Modal dashboard has the actual bill. Details: #18.",
    ]


def _section_table(
    results: Sequence[dict], baseline: dict | None, resolutions: Sequence[int]
) -> list[str]:
    plan = hr.jobs(resolutions)
    ordered = _ordered(results, resolutions)
    lines = ["## Table", ""]
    rows = []
    if baseline is not None:
        rows.append(_table_row(baseline, NOT_AVAILABLE, hr.classify_outcome(baseline), " (#17)"))
    for r in ordered:
        rows.append(_table_row(r, str(_attempt(r, results)), hr.classify_outcome(r)))
    lines += _table(
        [
            "resolution (px)",
            "patch tokens",
            "GPU",
            "attempt",
            "outcome",
            "peak VRAM train alloc / reserved (GiB)",
            "median s/step",
            "warm inference s/img",
            "cost in-container / wall (USD)",
            "run-id",
        ],
        rows,
    )
    lines.append("")
    if baseline is None:
        lines.append(
            "No 392 row: there is no `ok` #17 run of the backbone on "
            f"{SMOKE_GPU} at the smallest frozen resolution."
        )
        lines.append("")
    lines.append(
        "`peak VRAM ... at failure` is the value recorded when the job ran out of memory; `n/a` "
        "is a quantity the run never produced. Seconds per step are the median after the warm-up "
        "steps of the adapter; inference seconds are per image after one warm-up call."
    )
    lines.append("")
    lines.append("Jobs (the four runs of the issue, in order):")
    lines.append("")
    missing = []
    over = []
    for job in plan:
        found = hr.attempts_of(results, *job)
        if not found:
            missing.append(job)
        if len(found) > hr.MAX_ATTEMPTS:
            over.append(job)
        outcomes = ", ".join(hr.classify_outcome(r) for r in found) or "no result file"
        lines.append(f"- ({job[0]} px, {job[1]}): {len(found)} attempt(s): {outcomes}")
    lines.append("")
    lines.append(
        "Every job has a result file: "
        + ("yes." if not missing else "**NO**, missing " + ", ".join(map(str, missing)) + ".")
        + f" No job has more than {hr.MAX_ATTEMPTS} files: "
        + ("yes." if not over else "**NO**, " + ", ".join(map(str, over)) + ".")
    )
    lines.append("")
    upper = hr.spent_usd(results)
    known = [r for r in results if r.get("cost_usd_in_container") is not None]
    in_container = sum(r["cost_usd_in_container"] for r in known)
    unknown = len(results) - len(known)
    lines.append(
        f"**Total spend** ({len(results)} run(s) of this issue, failed and rerun runs included, "
        f"computed from the unrounded values in the result files): {_usd(upper, 4)} upper bound "
        f"(wall-clock), {_usd(in_container, 4)} in-container"
        + (f" (not counting {unknown} run(s) with no in-container time)" if unknown else "")
        + f". The upper bound is {100 * upper / hr.ISSUE_CAP_USD:.1f}% of the "
        f"{_usd(hr.ISSUE_CAP_USD, 2)} cap of this issue; remainder "
        f"{_usd(hr.ISSUE_CAP_USD - upper, 4)} "
        f"({'within the cap' if upper <= hr.ISSUE_CAP_USD else '**OVER THE CAP**'})."
    )
    lines.append("")
    lines += ledger_row_text(results, resolutions)
    lines.append("")
    return lines


# --- Checks -------------------------------------------------------------------------------------


def _not_reached(outcome: str) -> str:
    return f"not reached: {outcome}"


def _check_config(r: dict, baseline: dict | None, outcome: str) -> str:
    if baseline is None:
        return "no #17 run selected: nothing to compare with"
    fields = (
        ("steps", ("params", "steps")),
        ("seed", ("params", "seed")),
        ("batch size", ("train", "batch_size")),
        ("backbone", ("backbone",)),
        ("dev images per group", ("params", "per_group")),
        ("split_file_sha256", ("split_file_sha256",)),
        ("config_sha256", ("config_sha256",)),
        ("submodule_commit", ("submodule_commit",)),
        ("training image count", ("data", "train_images")),
    )
    differing, missing = [], []
    for name, path in fields:
        mine, theirs = _get(r, *path), _get(baseline, *path)
        if mine is None:
            missing.append(name)
        elif mine != theirs:
            differing.append(f"{name}: {_short(mine)} vs {_short(theirs)}")
    if differing:
        text = "differs: " + "; ".join(differing)
        return text + (
            f" (also {_not_reached(outcome)} for {', '.join(missing)})" if missing else ""
        )
    if missing:
        return f"identical on the recorded fields; {_not_reached(outcome)} for {', '.join(missing)}"
    return "identical"


def _check_timeout(r: dict) -> str:
    expected = math.floor(hr.JOB_BUDGET_USD / st.price_per_second(r["gpu"]))
    recorded = r.get("timeout_seconds")
    verdict = "pass" if recorded == expected else "FAIL"
    return f"{verdict} (recorded {recorded} s; floor({_usd(hr.JOB_BUDGET_USD, 2)} / price) = {expected} s)"


def _check_mechanism(positions: dict | None, outcome: str) -> str:
    if positions is None:
        return _not_reached(outcome)
    if positions.get("has_interpolate_pos_encoding") is True and not positions.get(
        "rope_module_names"
    ):
        mechanism = "interpolation"
    elif positions.get("rope_module_names"):
        mechanism = "rope"
    else:
        mechanism = "unknown"
    return f"{mechanism}; recorded `positions`: `{json.dumps(positions, sort_keys=True)}`"


def _check_grid(positions: dict | None, resolution: int, outcome: str) -> str:
    if positions is None:
        return _not_reached(outcome)
    expected = tokens_per_image(resolution, PATCH)
    got = positions.get("encoder_token_count")
    side = resolution // PATCH
    verdict = "adapts" if got == expected else "does not adapt"
    return (
        f"{verdict} (encoder_token_count {got}; expected ({resolution} / {PATCH})^2 = {expected}, "
        f"a {side} x {side} grid)"
    )


def _finite(flag: object, outcome: str, what: str) -> str:
    if flag is None:
        return f"{what}: {_not_reached(outcome)}"
    return f"{what}: {'yes' if flag else '**NO**'}"


def _check_finite(r: dict, outcome: str) -> str:
    train = _finite(
        _get(r, "train", "loss_all_finite"), outcome, "training loss finite at every step"
    )
    step = _get(r, "train", "nonfinite_step")
    if step is not None:
        train += f" (first non-finite step {step})"
    inference = _finite(
        _get(r, "inference", "outputs_all_finite"), outcome, "inference outputs finite"
    )
    return f"{train}; {inference}"


def _check_shape(r: dict, outcome: str) -> str:
    ok = _get(r, "inference", "map_shapes_ok")
    if ok is None:
        return _not_reached(outcome)
    expected = _get(r, "inference", "expected_map_shape")
    return f"{'pass' if ok else 'FAIL'} (recorded expected_map_shape {expected})"


def _check_guard(r: dict, outcome: str) -> str:
    log = r.get("holdout_log_exists")
    if log is None:
        holdout = (
            f"holdout opens: {_not_reached(outcome)} (the holdout access log is checked at the end)"
        )
    elif log:
        holdout = "holdout opens: **a holdout access log existed after the run**"
    else:
        holdout = "holdout opens: 0 (no holdout access log existed after the run)"
    return (
        f"no checkpoint saved, no metric computed (the job has no code path for either); {holdout}"
    )


def _section_checks(
    results: Sequence[dict], baseline: dict | None, resolutions: Sequence[int]
) -> list[str]:
    lines = ["## Checks", ""]
    if baseline is not None:
        lines.append(
            f"Line (a) compares with the #17 run of the 392 row, `{baseline['run_id']}`. Every "
            "line is generated from the result file of the run."
        )
        lines.append("")
    if not results:
        return lines + ["No result file.", ""]
    for r in _ordered(results, resolutions):
        outcome = hr.classify_outcome(r)
        res = hr.resolution_of(r)
        positions = r.get("positions")
        lines.append(
            f"### `{r['run_id']}` ({res} px, {r['gpu']}, attempt {_attempt(r, results)}, "
            f"outcome {outcome})"
        )
        lines.append("")
        lines += [
            f"- (a) configuration against #17: {_check_config(r, baseline, outcome)}",
            f"- (b) timeout: {_check_timeout(r)}",
            f"- (c) positional encoding mechanism: {_check_mechanism(positions, outcome)}",
            f"- (d) token grid: {_check_grid(positions, res, outcome)}",
            f"- (e) finiteness: {_check_finite(r, outcome)}",
            f"- (f) anomaly map shape: {_check_shape(r, outcome)}",
            f"- (g) guard: {_check_guard(r, outcome)}",
        ]
        if r.get("problems"):
            lines.append(
                f"- recorded problems: {_one_line('; '.join(map(str, r['problems'])), 600)}"
            )
        lines.append("")
    return lines


# --- GPU and cost -------------------------------------------------------------------------------


def _verdict_word(usd: float, cap: float) -> str:
    return "within" if usd <= cap else "**EXCEEDS**"


def _section_gpu_cost(
    results: Sequence[dict], baseline: dict | None, resolutions: Sequence[int]
) -> list[str]:
    small, large = hr.GPUS[0], hr.GPUS[-1]
    larger_res = sorted({int(r) for r in resolutions})[1:]
    lines = ["## GPU and cost", ""]

    # (a) larger GPU needed?
    lines += [
        f"**(a) Larger GPU needed** (iff the {small} run is not `ok` and the {large} run is `ok`):",
        "",
    ]
    rows = []
    for res in larger_res:
        o_small, o_large = _outcome_of(results, (res, small)), _outcome_of(results, (res, large))
        needed = "larger GPU needed" if o_small != "ok" and o_large == "ok" else "not needed"
        rows.append((res, o_small, o_large, needed))
    lines += _table(["resolution (px)", f"{small} outcome", f"{large} outcome", "result"], rows)
    lines.append("")

    # (b) L40S versus L4
    lines.append(f"**(b) {large} against {small}** (seconds and USD per training step):")
    lines.append("")
    for res in larger_res:
        a, b = _ok_run(results, (res, small)), _ok_run(results, (res, large))
        if a and b:
            ta, tb = _step(a), _step(b)
            ca, cb = cost_per_step(ta, small), cost_per_step(tb, large)
            lines.append(
                f"- {res} px: {small} {ta:.3f} s and {_usd(ca, 6)} per step; {large} {tb:.3f} s and "
                f"{_usd(cb, 6)} per step; difference ({large} minus {small}) {tb - ta:+.3f} s and "
                f"{cb - ca:+.6f} USD per step."
            )
        elif a or b:
            run, other = (a, large) if a else (b, small)
            gpu = small if a else large
            lines.append(
                f"- {res} px: {gpu} {_step(run):.3f} s and {_usd(cost_per_step(_step(run), gpu), 6)} "
                f"per step; no comparison: {_outcome_of(results, (res, other))} on {other}."
            )
        else:
            lines.append(
                f"- {res} px: no measurement: {_outcome_of(results, (res, small))} on {small}, "
                f"{_outcome_of(results, (res, large))} on {large}."
            )
    lines.append("")

    # (c) projected round-0 cost at the cheapest ok GPU
    lines.append(
        f"**(c) Projected cost of {ROUND0_STEPS} round-0 steps** at the cheapest `ok` GPU of each "
        "resolution ([H]: the measured median step time x price x steps; model loading and "
        "inference are not included):"
    )
    lines.append("")
    rows = []
    costs: dict[int, float | None] = {}
    smallest = min(resolutions)
    if baseline is not None:
        usd = cost_per_step(_step(baseline), baseline["gpu"]) * ROUND0_STEPS
        costs[smallest] = usd
        rows.append((f"{smallest} (#17)", baseline["gpu"], f"{_step(baseline):.3f}", _usd(usd, 2)))
    else:
        costs[smallest] = None
        rows.append((smallest, NOT_AVAILABLE, NOT_AVAILABLE, "no projection: no #17 run"))
    for res in larger_res:
        candidates = [
            (cost_per_step(_step(r), gpu), i, gpu, r)
            for i, gpu in enumerate(hr.GPUS)
            if (r := _ok_run(results, (res, gpu)))
        ]
        if not candidates:
            costs[res] = None
            rows.append((res, NOT_AVAILABLE, NOT_AVAILABLE, "no projection: no `ok` run"))
            continue
        per_step, _, gpu, run = min(candidates, key=lambda c: (c[0], c[1]))
        costs[res] = per_step * ROUND0_STEPS
        rows.append((res, gpu, f"{_step(run):.3f}", _usd(costs[res], 2)))
    lines += _table(
        ["resolution (px)", "cheapest ok GPU", "median s/step", f"{ROUND0_STEPS} steps (USD)"], rows
    )
    lines.append("")
    exceeded = False
    c20 = costs[smallest]
    lines.append(
        f"- #20 ({smallest} px): "
        + (
            f"{_usd(c20, 2)} {_verdict_word(c20, CAP_SMALLEST_USD)} the {_usd(CAP_SMALLEST_USD, 2)} cap."
            if c20 is not None
            else "not computable (no projection)."
        )
    )
    exceeded = exceeded or (c20 is not None and c20 > CAP_SMALLEST_USD)
    others = [costs[r] for r in larger_res]
    rest_text = " + ".join(str(r) for r in larger_res) or "(none)"
    if others and all(c is not None for c in others):
        c23 = sum(others)
        lines.append(
            f"- #23 ({rest_text} px together): {_usd(c23, 2)} {_verdict_word(c23, CAP_OTHERS_USD)} "
            f"the {_usd(CAP_OTHERS_USD, 2)} cap."
        )
        exceeded = exceeded or c23 > CAP_OTHERS_USD
    else:
        lines.append(
            f"- #23 ({rest_text} px together): not computable (a resolution has no `ok` run)."
        )
        exceeded = exceeded or any(c is not None and c > CAP_OTHERS_USD for c in others)
    if exceeded:
        lines.append("")
        lines.append("stop and review before any dev score (plan section 14, 2026-11-25)")
    lines.append("")

    # (d) measured against the linear projection from the 392 run
    lines.append(
        f"**(d) Measured against the linear-in-tokens projection from 392 ({small} `ok` runs):**"
    )
    lines.append("")
    any_d = False
    for res in larger_res:
        run = _ok_run(results, (res, small))
        if run is None:
            continue
        any_d = True
        if baseline is None:
            lines.append(f"- {res} px: no #17 run to project from.")
            continue
        projected = projected_training(baseline, res, small)["step_seconds"]
        lines.append(
            f"- {res} px: measured {_step(run):.3f} s per step; projection {projected:.3f} s; "
            f"measured / projected = {_step(run) / projected:.2f}."
        )
    if not any_d:
        lines.append(f"- no `ok` {small} run.")
    lines.append("")
    return lines


# --- Plan 14 draft ------------------------------------------------------------------------------


def _peak_at_failure(r: dict) -> float | None:
    oom = r.get("train_oom")
    if oom:
        return oom["peak_alloc_mib"]
    return _get(r, "train", "peak_alloc_mib")


def plan_draft_row(results: Sequence[dict], resolutions: Sequence[int]) -> str | None:
    """The draft plan section 14 row (Vietnamese) for the last job (largest resolution, last GPU),
    or ``None`` when that run is ``ok`` or has no result file."""
    plan = hr.jobs(resolutions)
    if not plan:
        return None
    job = plan[-1]
    final = _final(results, job)
    if final is None or hr.classify_outcome(final) == "ok":
        return None
    res, gpu = job
    outcome = hr.classify_outcome(final)
    problem = _one_line((final.get("problems") or ["không có lý do ghi nhận"])[0], 200)
    peak = _peak_at_failure(final)
    total = final.get("gpu_total_mib")
    vram = (
        f"đỉnh VRAM lúc lỗi {_vn(st.gib(peak), 2)} GiB so với {_vn(st.gib(total), 2)} GiB của GPU"
        if peak is not None and total is not None
        else "đỉnh VRAM lúc lỗi: không ghi nhận"
    )
    measured = [
        (r, g)
        for r in sorted({int(x) for x in resolutions})[1:]
        for g in hr.GPUS
        if _ok_run(results, (r, g))
    ]
    if measured:
        best = max(r for r, _ in measured)
        gpus = ", ".join(g for r, g in measured if r == best)
        proposal = f"dùng {best}px (đã đo `ok` trên {gpus} trong #18)"
    else:
        proposal = "không có mức thay thế đã đo"
    return (
        f"| {DRAFT_DATE_CELL} | Độ phân giải {res}px không chạy được trên {gpu} trong smoke test "
        f"(#18): kết quả `{outcome}`, run `{final['run_id']}`, vấn đề ghi nhận đầu tiên: {problem}; "
        f"{vram}. [H] Đề xuất mức thay thế: {proposal}. Mọi mức thay thế khác cần smoke test "
        "riêng trước khi dùng | Số đo [M] của #18 "
        f"(`{RESULTS_DIR_TEXT}`); chủ dự án quyết định, không đổi cấu hình hay kế hoạch trước đó |"
    )


def _section_plan14(results: Sequence[dict], resolutions: Sequence[int]) -> list[str]:
    lines = ["## Plan 14 draft", ""]
    plan = hr.jobs(resolutions)
    if not plan:
        return lines + ["no draft entry: no job.", ""]
    res, gpu = plan[-1]
    final = _final(results, plan[-1])
    if final is None:
        return lines + [f"not generated: no result file for ({res} px, {gpu}).", ""]
    row = plan_draft_row(results, resolutions)
    if row is None:
        lines.append(f"no draft entry: {res} ran on {gpu}")
        lines.append("")
        return lines
    lines.append(
        f"The ({res} px, {gpu}) run did not end `ok`. Draft row for `_docs/plan.md` section 14 "
        "(`| Ngày | Thay đổi | Lý do |`); nothing in the plan, `configs/` or `split.json` is "
        "changed:"
    )
    lines.append("")
    lines.append("```text")
    lines.append(row)
    lines.append("```")
    lines.append("")
    lines.append(OWNER_DECISION_FIELD)
    lines.append("")
    return lines


# --- Differences --------------------------------------------------------------------------------


def _section_differences(results: Sequence[dict], resolutions: Sequence[int]) -> list[str]:
    lines = ["## Differences", ""]
    lines.append(
        "The first list is rendered from `DEVIATIONS` in `project1.dinomaly2_adapter` (its single "
        "source), unchanged. Upstream code was not edited or patched."
    )
    lines.append("")
    rows = [(i, d.topic, d.upstream, d.this_run) for i, d in enumerate(DEVIATIONS, start=1)]
    lines += _table(["#", "topic", "upstream [P]", "this run"], rows)
    lines.append("")
    lines.append(
        "New in this issue (each [P] with the line of the pinned submodule that was read):"
    )
    lines.append("")
    plan = hr.jobs(resolutions)
    larger = sorted({res for res, _ in plan})
    larger_text = ", ".join(f"{r} px" for r in larger)
    side_text = ", ".join(f"{r // PATCH} x {r // PATCH}" for r in larger)
    gpu_used: dict[str, float] = {}
    for r in results:
        if r.get("gpu_total_mib") is not None:
            gpu_used[r["gpu"]] = r["gpu_total_mib"]
    gpus = (
        ", ".join(f"{g} ({st.gib(m):.1f} GiB)" for g, m in sorted(gpu_used.items()))
        if gpu_used
        else "no GPU memory recorded"
    )
    shapes = sorted(
        {json.dumps(r["positions"].get("pos_embed_shape")) for r in results if r.get("positions")}
    )
    pos_text = ", ".join(shapes) if shapes else "not recorded"
    side = UPSTREAM_ENCODER_IMG_SIZE // PATCH
    new_rows = [
        (
            "Resolutions outside the documented setup",
            "The README commands use `--crop_size 392` or `280` (`README.md:170-199`); no run at "
            f"{larger_text} is documented there [P].",
            f"The jobs run at {larger_text}.",
        ),
        (
            "Hardware",
            f"{UPSTREAM_HARDWARE} [P].",
            f"{gpus} [M]; speed and VRAM numbers need not carry over to the upstream hardware [A].",
        ),
        (
            "Position-embedding grid",
            f"The encoder is built with `img_size={UPSTREAM_ENCODER_IMG_SIZE}` "
            "(`models/vit_encoder.py:64`), so its learned `pos_embed` covers a "
            f"{side} x {side} patch grid plus the class token (`dinov2/models/vision_transformer.py:110`); "
            "other sizes use bicubic interpolation of it (`dinov2/models/vision_transformer.py:179-207`) "
            "with offset 0.1 and no anti-aliasing (`models/vit_encoder.py:67-68`); the text `rope` "
            "does not occur in either file (case-insensitive search) [P].",
            f"Token grids {side_text} per side at {larger_text}; recorded `pos_embed_shape`: "
            f"{pos_text} [M].",
        ),
        (
            "One job per (resolution, GPU)",
            "One run is one `dinomaly_2D.py` invocation on one GPU chosen by `--cuda` "
            "(`dinomaly_2D.py:280`) [P].",
            f"{len(plan)} separate Modal jobs, one per (resolution, GPU), each with its own timeout "
            "and result file; no checkpoint is kept between them.",
        ),
    ]
    lines += _table(["topic", "upstream [P]", "this issue"], new_rows)
    lines.append("")
    return lines


def _section_reproduce(resolutions: Sequence[int]) -> list[str]:
    larger = "|".join(str(r) for r in sorted({int(x) for x in resolutions})[1:])
    return [
        "## Reproduce",
        "",
        "```bash",
        "git submodule update --init --recursive",
        f"{ESTIMATE_COMMAND}   # the [H] estimate, posted on #18 before the first job",
        f"uv run modal run modal_jobs/smoke_highres.py --gpu <{'|'.join(hr.GPUS)}> "
        f"--resolution <{larger}> --seed {hr.SEED}   # Windows: PYTHONUTF8=1; one job at a time",
        f"{REGENERATE_COMMAND}   # this whole report",
        "```",
        "",
        "The job refuses to start (`project1.smoke_highres.launch_check`, refusal ids "
        f"{', '.join(f'`{r}`' for r in hr.REFUSALS)}) unless the job is one of the four, in order, "
        f"not done, with the right seed and within the {_usd(hr.ISSUE_CAP_USD, 2)} cap. A rerun "
        "beyond the cap needs the owner's approval, logged in #55.",
        "",
    ]


# =================================================================================================
# entry points
# =================================================================================================


def render_report(
    results: Sequence[dict],
    baseline_results: Sequence[dict],
    *,
    resolutions: Sequence[int],
) -> str:
    """The whole report as one string (LF line endings, ends with a newline)."""
    baseline = baseline_run(baseline_results, resolutions)
    lines = [
        "# Smoke test at the larger resolutions: Dinomaly2 on Modal (task #18)",
        "",
        f"<!-- Generated by `{REGENERATE_COMMAND}`; do not edit by hand. -->",
        "",
        "Labels: [P] statement of the Dinomaly2 repo or paper (with its source), [M] our "
        "measurement, [H] hypothesis or extrapolation, [A] assumption. Nothing here is a baseline: "
        "no checkpoint was saved, no metric was computed, and the holdout was not opened. Every "
        "number, table and data-dependent sentence below is produced by "
        f"`{REGENERATE_COMMAND}` from the result files in `{RESULTS_DIR_TEXT}/` (and, for the 392 "
        f"row, `{BASELINE_RESULTS_DIR_TEXT}/`, read only).",
        "",
    ]
    lines += _section_parameters(resolutions)
    lines += _section_table(results, baseline, resolutions)
    lines += _section_checks(results, baseline, resolutions)
    lines += _section_gpu_cost(results, baseline, resolutions)
    lines += _section_plan14(results, resolutions)
    lines += _section_differences(results, resolutions)
    lines += _section_reproduce(resolutions)
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """``--estimate``, or ``<results_dir> <report.md>`` (writes the report, prints the ledger text)."""
    args = list(sys.argv[1:] if argv is None else argv)
    usage = (
        "usage: python -m project1.smoke_highres_report --estimate\n"
        "       python -m project1.smoke_highres_report <results_dir> <report.md>"
    )
    if args != ["--estimate"] and len(args) != 2:
        print(usage, file=sys.stderr)
        return 2
    from project1.core.config import load_config  # needs pydantic/PyYAML; kept out of module import

    repo_root = Path(__file__).resolve().parents[3]
    resolutions = list(load_config(repo_root / "configs" / "round0.yaml").resolutions)
    baseline = st.load_results(repo_root / BASELINE_RESULTS_DIR_TEXT)
    if args == ["--estimate"]:
        sys.stdout.buffer.write(render_estimate(baseline, resolutions).encode("utf-8"))
        sys.stdout.flush()
        return 0
    results = st.load_results(Path(args[0]))
    if not results:
        print(f"no result files in {args[0]}", file=sys.stderr)
        return 1
    out = Path(args[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(render_report(results, baseline, resolutions=resolutions))
    text = "\n".join(ledger_row_text(results, resolutions)) + "\n"
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
