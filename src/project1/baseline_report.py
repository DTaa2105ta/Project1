"""Generate ``reports/baseline_392/report.md`` from the result files of task #20.

One command regenerates the whole report (and prints the ledger row text for issue #55)::

    uv run python -m project1.baseline_report reports/baseline_392/results reports/baseline_392/report.md

The result files are written by ``modal_jobs/train_392.py``: ``<run-id>.json`` for a training job
(``job`` = ``train``) and ``<run-id>.loadback.json`` for the separate load-back job (``job`` =
``loadback``). Every number, table and data-dependent sentence below is computed from them (and
from ``configs/round0.yaml``); what cannot be computed is marked [H] and kept apart from [M]
(measured). [P] is a statement of the Dinomaly2 repo or paper with its source, [A] an assumption.

Parameters are read from the ``params`` of the records (the job writes the values it used, read from
its named constants), so the report never types a second copy of them. The text after "source" in
the parameter table is a pointer, not a value. Output is UTF-8 with LF line endings, has no absolute
path and no generation time, and is byte-identical across runs. Torch-free.
"""

from __future__ import annotations

import re
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from project1 import smoke_test as st
from project1.dinomaly2_adapter import DEVIATIONS
from project1.smoke_report import (
    PAPER_ID,
    PAPER_LR_QUOTE,
    UPSTREAM_ENV,
    UPSTREAM_HARDWARE,
)

ISSUE = 20
RESULTS_DIR_TEXT = "reports/baseline_392/results"
REPORT_PATH_TEXT = "reports/baseline_392/report.md"
REGENERATE_COMMAND = (
    f"uv run python -m project1.baseline_report {RESULTS_DIR_TEXT} {REPORT_PATH_TEXT}"
)
TRAIN_COMMAND = "uv run modal run modal_jobs/train_392.py --seed 9"
LOADBACK_COMMAND = "uv run modal run modal_jobs/train_392.py --seed 9 --loadback <run-id>"
JOB_TRAIN, JOB_LOADBACK = "train", "loadback"
MILESTONES = 10  # the loss table shows the loss at every 1/MILESTONES of the steps
NOT_AVAILABLE = "not available"
NOT_SPECIFIED = "not specified"

# Adapter topics whose ``this_run`` text was written for the smoke test (issue #17). They are
# rendered unedited (the single source) and followed by this note, so the table is not misread.
SMOKE_WORDING = {
    "Training length": "Adapter text written for the smoke test; this run's length is the row "
    "'Training length (run parameter)' below.",
    "Evaluation and checkpoints": "Adapter text written for the smoke test; this run saves a "
    "checkpoint (section 1) and still computes no metric.",
}
NOT_EXERCISED_TOPICS = (
    "Anomaly map and image score (inference)",
    "Score aggregation",
)
NOT_EXERCISED_NOTE = "Not exercised by this issue (it has no inference step; inference is #21)."

# Statements of the upstream repo and paper [P], with their source (the smoke report, section 6/8).
P_BACKBONE = (
    "repo default `dinov2reg_vit_small_14` (`dinomaly_2D.py:261`); the paper's section III-A "
    "describes a ViT-Base example and section IV-A lists ViT-S/B/L [P]"
)
P_STEPS = "40000 (`--total_iters`, `dinomaly_2D.py:278`) [P]"
P_LR = (
    "repo: 100-step warm-up, then constant (`final_ratio=1.0`, `dinomaly_2D.py:177-179`); paper: "
    f'warm-up, then "{PAPER_LR_QUOTE}" (section IV-A) [P]'
)
P_BATCH = "16, hard-coded (`dinomaly_2D.py`) [P]"
P_UPSTREAM_DEFAULT = "upstream default of `dinomaly_2D.py` (argparse), same value [P]"
P_RESOLUTION = "`Resize(448)` + `CenterCrop(392)` (README `--image_size 448 --crop_size 392`) [P]"
P_GPU = f"{UPSTREAM_HARDWARE} [P]"

# --- judgement fields [H], kept apart from the measured values ----------------------------------
DETERMINISM_FIELD = "Determinism and expected variation"
DETERMINISM_TEXT = (
    "[H] This run used one training seed, so it gives **no estimate of run-to-run variance**: how "
    "far another seed would move the loss curve, the checkpoint or any later metric is unknown. "
    "The job fixes the seed and the cuDNN flags of upstream's `setup_seed`, but some GPU "
    "operations can still be nondeterministic, so even a rerun with seed 9 may not reproduce this "
    "checkpoint bit for bit. The load-back comparison (section 4) only shows that one saved model "
    "reproduces one loss value on one batch."
)
HUMAN_ENTRY = "[H] Entry by a human (expected variation, determinism judgement): *(empty)*"


# =================================================================================================
# pure computations (tested with hand-computed synthetic results)
# =================================================================================================


def check_fraction_count(n_steps: int, fraction: float) -> int:
    """Number of steps in the first/last window: ``max(1, int(n_steps * fraction))``."""
    return max(1, int(n_steps * fraction))


def loss_medians(losses: Sequence[float], fraction: float) -> tuple[float, float, int]:
    """``(median of the first window, median of the last window, window size)``.

    The window is ``check_fraction_count(len(losses), fraction)`` steps (``int`` rounds down, at
    least 1). Raises ``ValueError`` for an empty list. The median of an even window is the mean of
    its two middle values (``statistics.median``).
    """
    if not losses:
        raise ValueError("no losses")
    n = check_fraction_count(len(losses), fraction)
    return statistics.median(losses[:n]), statistics.median(losses[-n:]), n


def loss_decreased(losses: Sequence[float], fraction: float) -> bool:
    """True iff the median of the last window is **lower** than the median of the first window.

    Equal medians (a flat loss) count as "did not decrease".
    """
    first, last, _ = loss_medians(losses, fraction)
    return last < first


def milestone_steps(n_steps: int, parts: int = MILESTONES) -> list[int]:
    """1-based step numbers ``1`` and ``round(n_steps * k / parts)`` for ``k = 1..parts`` (unique)."""
    steps = [1] + [max(1, round(n_steps * k / parts)) for k in range(1, parts + 1)]
    return sorted(set(steps))


def cap_statement(upper_usd: float, cap_usd: float) -> str:
    """``within cap`` iff the cost upper bound is not above the cap, else ``EXCEEDS the cap by``."""
    if upper_usd <= cap_usd:
        return f"within cap (upper bound {_usd(upper_usd)} <= cap {_usd(cap_usd, 2)})"
    return f"**EXCEEDS the cap by {_usd(upper_usd - cap_usd)}** (cap {_usd(cap_usd, 2)})"


def losses_equal(saved: float, recomputed: float, tolerance: float) -> bool:
    """The load-back rule: ``|saved - recomputed| <= tolerance`` (tolerance 0 = exact equality)."""
    return abs(saved - recomputed) <= tolerance


def seed_keys(config_dump: dict) -> list[str]:
    """Dotted keys of a dumped config that contain ``seed`` (a frozen config should have only
    ``split.seed``)."""
    found: list[str] = []

    def walk(node: object, prefix: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{prefix}.{key}" if prefix else str(key))
        elif "seed" in prefix.lower():
            found.append(prefix)

    walk(config_dump, "")
    return sorted(found)


def _usd(value: float, digits: int = 3) -> str:
    return f"${value:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _num(value: float) -> str:
    """A float with 6 significant digits (the loss values of tables)."""
    return f"{value:.6g}"


def _runs(results: Sequence[dict], job: str) -> list[dict]:
    return sorted((r for r in results if r.get("job") == job), key=lambda r: r["run_id"])


def baseline_run(results: Sequence[dict]) -> dict | None:
    """The run the report details: the latest successful training run, else the latest one."""
    trains = _runs(results, JOB_TRAIN)
    ok = [r for r in trains if r.get("ok")]
    return (ok or trains or [None])[-1]


def loadback_of(results: Sequence[dict], run_id: str) -> dict | None:
    """The latest load-back record of ``run_id`` (``None`` when none exists)."""
    found = [r for r in _runs(results, JOB_LOADBACK) if r["run_id"] == run_id]
    return found[-1] if found else None


def spend_totals(results: Sequence[dict]) -> dict:
    """Totals over every record of the issue (training and load-back, failed ones included)."""
    known = [r for r in results if r.get("seconds") is not None]
    return {
        "n_jobs": len(results),
        "in_container_usd": sum(r["cost_usd_in_container"] for r in known),
        "gpu_hours": sum(r["gpu_hours"] for r in known),
        "n_unknown": len(results) - len(known),
        "upper_usd": sum(float(r.get("cost_usd_upper") or 0.0) for r in results),
    }


def ledger_date(results: Sequence[dict]) -> str:
    """``YYYY-MM-DD`` of the latest run id's UTC stamp (a datum of the results, not a clock)."""
    stamps = [m.group(1) for r in results if (m := re.search(r"-(\d{8})T", str(r.get("run_id"))))]
    if not stamps:
        return "(no run id)"
    s = max(stamps)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def ledger_row_text(results: Sequence[dict]) -> list[str]:
    """The row for ``#55``: issue, cap, spent (upper bound), remaining, date, run-id."""
    totals = spend_totals(results)
    base = baseline_run(results)
    cap = float(base["params"]["cap_usd"]) if base else float("nan")
    run_ids = ", ".join(sorted({r["run_id"] for r in results}))
    return [
        f"Ledger row for #{ISSUE} (for #55; the table there is the owner's to edit):",
        "",
        "| Issue | Cap | Spent | Remaining | Date | Run-id |",
        "|---|---|---|---|---|---|",
        f"| #{ISSUE} | {_usd(cap, 2)} | {_usd(totals['upper_usd'], 2)} (upper bound, wall-clock; "
        f"{_usd(totals['in_container_usd'], 2)} in-container) | "
        f"{_usd(cap - totals['upper_usd'], 2)} | {ledger_date(results)} | {run_ids} |",
        "",
        f"{totals['n_jobs']} launch(es) (training and load-back). Estimated from Modal list prices "
        "(GPU + reserved CPU/memory); the Modal dashboard has the actual bill.",
    ]


# =================================================================================================
# report sections
# =================================================================================================


def _yes(flag: object) -> str:
    return "yes" if flag is True else "**NO**"


def _section_result(results: Sequence[dict], split_seed: int) -> list[str]:
    trains = _runs(results, JOB_TRAIN)
    lines = ["## 1. Result [M]", ""]
    if not trains:
        return lines + ["No training result file: nothing was run.", ""]
    n_ok = sum(1 for r in trains if r.get("ok"))
    lines.append(f"{n_ok} of {len(trains)} training job(s) completed ok.")
    lines.append("")
    rows = [
        (
            r["run_id"],
            "ok" if r.get("ok") else "**stopped / failed**",
            "; ".join(r.get("problems") or []) or "none",
        )
        for r in trains
    ]
    lines += _table(["run id", "outcome", "problems"], rows)
    lines.append("")
    base = baseline_run(results)
    if base is None or not base.get("ok"):
        return lines + ["No successful run: no checkpoint was written under a baseline path.", ""]
    lb = loadback_of(results, base["run_id"])
    train, data, ck = base["train"], base["data"], base["checkpoint"]
    meta = lb.get("metadata") if lb else None
    seed_text = (
        f"{meta['seed']} (from `run_metadata.json`); `split.seed` = {split_seed} (from the "
        f"config): {'differs' if meta['seed'] != split_seed else '**EQUAL**'}"
        if meta
        else f"{base['params']['seed']} (job argument; `run_metadata.json` not read back yet)"
    )
    rows = [
        ("Run id", f"`{base['run_id']}`"),
        ("Backbone", f"`{base['backbone']}`"),
        ("GPU", base["gpu"]),
        ("Resolution (px)", base["params"]["resolution"]),
        (
            "Training steps run / requested",
            f"{train['steps']} / {train['steps_requested']} (batch size {train['batch_size']})",
        ),
        (
            "Training images (good, three classes)",
            f"{data['train_images']} ({', '.join(f'{k}: {v}' for k, v in sorted(data['per_class'].items()))})",
        ),
        (
            "Epochs (steps x batch / training images)",
            f"{train['steps'] * train['batch_size'] / data['train_images']:.2f}",
        ),
        (
            "Training ids checked",
            f"{data['train_images']} ids, all `<class>/train/good/...`: {_yes(data['all_train_good'])};"
            f" none of them in `split.json` (dev or holdout): {_yes(data['none_in_split'])}",
        ),
        ("Training seed", seed_text),
        ("Frozen config sha256", f"`{base['config_sha256']}`"),
        ("`split.json` document sha256 (`split_hash`)", f"`{base['split_hash']}`"),
        ("Dinomaly2 submodule commit", f"`{base['submodule_commit']}`"),
        (
            "Project git commit",
            f"`{base['project_git_commit']}` (dirty at launch: {base['project_git_dirty']})",
        ),
        (
            "Hash checks (local, before launch / in the container)",
            f"config {_yes(base['preflight']['config_ok'])} / {_yes(base['preflight_container']['config_ok'])}; "
            f"split {_yes(base['preflight']['split_ok'])} / {_yes(base['preflight_container']['split_ok'])}",
        ),
        (
            "Holdout opens",
            "0 (no holdout access log after the run)"
            if not base["holdout_log_exists"]
            else "**a holdout access log existed**",
        ),
        ("Checkpoint (path relative to the Volume root, not committed)", f"`{ck['path']}`"),
        ("Checkpoint size / sha256", f"{ck['bytes']} bytes / `{ck['sha256']}`"),
        (
            "MLflow run (file store on Volume `project1-mlflow`, directory `runs`)",
            f"`{base['mlflow']['mlflow_run_id']}` (run kind `train`, slot `{base['run_id']}`)",
        ),
    ]
    lines += _table(["item", "value"], rows)
    lines.append("")
    return lines


def _section_parameters(results: Sequence[dict]) -> list[str]:
    base = baseline_run(results)
    lines = ["## 2. Parameters", ""]
    if base is None:
        return lines + ["No training result file.", ""]
    p = base["params"]
    lr = p["lr_schedule"]
    price = st.price_per_second(base["gpu"])
    rows = [
        ("Backbone", f"`{base['backbone']}`", "owner decision 2026-11-25 (plan section 14, D1)"),
        ("Training steps", p["steps"], "owner decision 2026-11-25 (plan section 14, D2)"),
        (
            "Learning-rate schedule",
            f"{lr['warmup_iters']}-step warm-up, then constant (`final_ratio` {lr['final_ratio']}; "
            f"`schedule_iters` {lr['schedule_iters']})",
            "owner decision 2026-11-25 (plan section 14, learning-rate row)",
        ),
        ("GPU", base["gpu"], "owner decision 2026-11-25 (plan section 14, D3)"),
        (
            "Resolution (px)",
            p["resolution"],
            "smallest entry of `resolutions` in the frozen config",
        ),
        (
            "CUDA allocator `PYTORCH_CUDA_ALLOC_CONF`",
            f"`{p['cuda_alloc_conf']}`",
            "plan section 14 (2026-11-25, 1022 px retest); #77 gate PASS",
        ),
        (
            "Training seed",
            p["seed"],
            "owner decision 2026-11-24 (plan section 14); job argument `--seed`",
        ),
        (
            "`split.seed` (config, only for the dev/holdout split)",
            p["split_seed"],
            "plan 7.2, `configs/round0.yaml`",
        ),
        (
            "Batch size / data-loader workers",
            f"{p['batch_size']} / {p['num_workers']}",
            "`project1.dinomaly2_adapter`; job constant",
        ),
        (
            "Dropout / loose-loss ratio / loose-loss factor",
            f"{p['dropout']} / {p['ll_ratio']} / {p['ll_factor']}",
            "`project1.dinomaly2_adapter`",
        ),
        (
            "Loose-loss ramp steps / gradient-clip norm",
            f"{p['loss_ramp_iters']} / {p['grad_clip_norm']}",
            "`project1.dinomaly2_adapter`",
        ),
        (
            "No-decrease rule: window",
            f"first and last {p['loss_check_fraction'] * 100:g}% of the steps",
            "[A] PM (issue #20)",
        ),
        ("Load-back batch", p["loadback_batch_rule"], "[A] PM (issue #20)"),
        ("Load-back tolerance", p["loadback_tolerance"], "[A] PM (issue #20)"),
        (
            f"GPU price, {base['gpu']} (USD/s)",
            f"{st.GPU_USD_PER_SECOND[base['gpu']]}",
            st.PRICE_SOURCE,
        ),
        (
            "CPU / memory price (USD per core-second / per GiB-second)",
            f"{st.CPU_USD_PER_CORE_SECOND} / {st.MEM_USD_PER_GIB_SECOND}",
            st.PRICE_SOURCE,
        ),
        (
            "Reserved CPU cores / memory (GiB)",
            f"{st.CPU_CORES:g} / {st.MEMORY_GIB}",
            "`project1.smoke_test`",
        ),
        (
            "Total price used for the cost (GPU + CPU + memory, USD/s)",
            f"{price:.7f}",
            "computed from the three lines above",
        ),
        (
            f"Cap of issue #{ISSUE} (USD)",
            f"{p['cap_usd']:.2f}",
            "owner decision 2026-11-24 (plan section 14); ledger #55",
        ),
        ("Training job timeout (s)", base["timeout_seconds"], "cap / total price per second"),
    ]
    lines += _table(["parameter", "value", "source"], rows)
    lines.append("")
    return lines


def _section_loss(results: Sequence[dict]) -> list[str]:
    base = baseline_run(results)
    lines = ["## 3. Training loss [M]", ""]
    if base is None:
        return lines + ["No training result file.", ""]
    if "train" not in base:
        return lines + [f"Run `{base['run_id']}` stopped before any training step.", ""]
    train = base["train"]
    losses = train["losses"]
    fraction = base["params"]["loss_check_fraction"]
    lines.append(
        f"Run `{base['run_id']}`: {len(losses)} of {train['steps_requested']} steps recorded; "
        f"the loss was finite at every recorded step: {_yes(train['loss_all_finite'])}."
        + (
            ""
            if train["loss_all_finite"]
            else f" First non-finite loss at step {train['nonfinite_step'] + 1}; the job stopped."
        )
    )
    lines.append("")
    if not losses:
        return lines + ["No loss was recorded.", ""]
    first, last, n = loss_medians(losses, fraction)
    ok = loss_decreased(losses, fraction)
    lines += _table(
        ["first step", "last step", "min", f"median of first {n}", f"median of last {n}"],
        [(_num(losses[0]), _num(losses[-1]), _num(min(losses)), _num(first), _num(last))],
    )
    lines.append("")
    lines.append(
        f"No-decrease rule (the median of the last {n} steps, {fraction * 100:g}% of the steps, "
        f"must be lower than the median of the first {n}): {_num(last)} "
        f"{'<' if ok else '>='} {_num(first)}, so the loss "
        f"**{'decreased' if ok else 'did not decrease'}** by the rule."
    )
    lines.append("")
    steps = milestone_steps(len(losses))
    lines += _table(["step", "loss"], [(s, _num(losses[s - 1])) for s in steps])
    lines.append("")
    lines.append(
        "The loss is upstream's training loss on the training batch of that step (train mode, "
        "dropout on). It shows that training ran and the loss went down, not detection quality; "
        "no metric on dev or holdout was computed. The full curve is in the MLflow run and in the "
        "result file."
    )
    lines.append("")
    return lines


def _section_loadback(results: Sequence[dict]) -> list[str]:
    base = baseline_run(results)
    lines = ["## 4. Load-back [M]", ""]
    if base is None or not base.get("ok"):
        return lines + ["No successful training run: there is no checkpoint to load back.", ""]
    lb = loadback_of(results, base["run_id"])
    if lb is None:
        return lines + [
            f"The load-back job has not been run for `{base['run_id']}` "
            f"(`{LOADBACK_COMMAND.replace('<run-id>', base['run_id'])}`).",
            "",
        ]
    lines.append(
        f"Separate job `{lb['run_id']}` ({lb['gpu']}): {'ok' if lb.get('ok') else '**failed**'}"
        + ("" if lb.get("ok") else f" ({'; '.join(lb.get('problems') or [])})")
        + "."
    )
    lines.append("")
    if lb.get("recomputed_loss") is None:
        return lines + ["No loss was recomputed.", ""]
    tol = lb["tolerance"]
    equal = losses_equal(lb["saved_loss"], lb["recomputed_loss"], tol)
    rows = [
        (
            "`run_metadata.json` read back with the `project1.contracts` reader",
            _yes(lb["metadata_read_ok"]),
        ),
        (
            "Checkpoint file sha256 equals the training record",
            _yes(lb["checkpoint_sha256_matches"]),
        ),
        (
            "Batch",
            f"{len(lb['batch_ids'])} ids: "
            + f"the first {len(lb['batch_ids'])} train ids in sorted order, model in eval mode",
        ),
        ("Loss saved at the end of training (stored in the checkpoint)", f"`{lb['saved_loss']!r}`"),
        ("Loss in the training record", f"`{lb['train_record_loss']!r}`"),
        ("Loss recomputed after loading the checkpoint", f"`{lb['recomputed_loss']!r}`"),
        (
            "Absolute difference (saved vs recomputed)",
            f"`{abs(lb['saved_loss'] - lb['recomputed_loss'])!r}`",
        ),
        ("Tolerance", f"`{tol!r}`"),
    ]
    lines += _table(["item", "value"], rows)
    lines.append("")
    lines.append(
        f"Rule: `|saved - recomputed| <= {tol!r}` (0 = exactly equal float32 values, same GPU type). "
        f"Applied: the two losses are **{'equal' if equal else 'NOT equal'}** under the rule."
        + (
            ""
            if equal
            else " The job reports the difference; the owner sets a tolerance, the engineer does not."
        )
    )
    lines.append("")
    return lines


def _section_spend(results: Sequence[dict]) -> list[str]:
    lines = ["## 5. Spend [M]", ""]
    if not results:
        return lines + ["No result file.", ""]
    ordered = sorted(results, key=lambda r: (r["run_id"], r["job"]))
    rows = []
    for r in ordered:
        sec = r.get("seconds")
        rows.append(
            (
                r["run_id"],
                r["job"],
                "ok" if r.get("ok") else "failed",
                "unknown" if sec is None else f"{sec:.1f}",
                "unknown" if sec is None else f"{r['gpu_hours']:.4f}",
                "unknown" if sec is None else _usd(r["cost_usd_in_container"], 4),
                f"{r['wall_seconds']:.1f}",
                _usd(r["cost_usd_upper"], 4),
                r["timeout_seconds"],
            )
        )
    lines += _table(
        [
            "run id",
            "job",
            "status",
            "in-container s",
            "GPU-h",
            "cost in-container",
            "wall s",
            "cost upper bound",
            "timeout s",
        ],
        rows,
    )
    lines.append("")
    totals = spend_totals(results)
    base = baseline_run(results)
    cap = float(base["params"]["cap_usd"])
    lines.append(
        f"**Total of issue #{ISSUE}** ({totals['n_jobs']} job(s), from the unrounded values in the "
        f"result files): {_usd(totals['in_container_usd'], 4)} in-container, "
        f"{_usd(totals['upper_usd'], 4)} upper bound, {totals['gpu_hours']:.4f} GPU-h in-container"
        + (
            f" (not counting {totals['n_unknown']} job(s) with no in-container time)"
            if totals["n_unknown"]
            else ""
        )
        + f". The upper bound is **{cap_statement(totals['upper_usd'], cap)}**."
    )
    lines.append("")
    lines.append(
        "In-container is the lower bound (model load, training, checkpoint); wall (measured on the "
        "launching machine: cold start, result transfer and any time the call waited for a GPU "
        "are included, though Modal does not bill a queued call) is the upper bound. Prices "
        "are Modal list prices (section 2); the image build time is not counted."
    )
    lines.append("")
    return lines


def _run_parameter_rows(base: dict) -> list[tuple[str, str, str]]:
    p, lr = base["params"], base["params"]["lr_schedule"]
    return [
        ("Backbone (run parameter)", P_BACKBONE, f"`{base['backbone']}`"),
        (
            "Training length (run parameter)",
            P_STEPS,
            f"{p['steps']} steps, owner decision 2026-11-25 (D2), the same at all three resolutions",
        ),
        (
            "Learning-rate schedule (run parameter)",
            P_LR,
            f"{lr['warmup_iters']}-step warm-up, then constant (`final_ratio` {lr['final_ratio']}), "
            "as the pinned upstream code; owner decision 2026-11-25. A deviation from the paper",
        ),
        ("Batch size (run parameter)", P_BATCH, f"{p['batch_size']}"),
        ("Dropout (run parameter)", P_UPSTREAM_DEFAULT, f"{p['dropout']}"),
        (
            "Loose-loss ratio and factor (run parameter)",
            P_UPSTREAM_DEFAULT,
            f"{p['ll_ratio']} and {p['ll_factor']}",
        ),
        (
            "Loose-loss ramp steps (run parameter)",
            "1000 (`dinomaly_2D.py:192-193`) [P]",
            f"{p['loss_ramp_iters']}",
        ),
        (
            "Gradient clipping max norm (run parameter)",
            "0.1 (`dinomaly_2D.py:201`) [P]",
            f"{p['grad_clip_norm']}",
        ),
        (
            "Input resolution (run parameter)",
            P_RESOLUTION,
            f"{p['resolution']} px, whole image resized (frozen config)",
        ),
        (
            "Training seed (run parameter)",
            "`setup_seed(1)` (`dinomaly_2D.py:64`) [P]",
            f"{p['seed']} (job argument; not in the config hash; differs from `split.seed` {p['split_seed']})",
        ),
        ("GPU (run parameter)", P_GPU, base["gpu"]),
        (
            "CUDA allocator (run parameter)",
            NOT_SPECIFIED,
            f"`PYTORCH_CUDA_ALLOC_CONF={p['cuda_alloc_conf']}`",
        ),
        (
            "Mixed precision (run parameter)",
            "none, fp32 [P]",
            "none, fp32 (not enabled by the job)",
        ),
    ]


def _section_differences(results: Sequence[dict]) -> list[str]:
    base = baseline_run(results)
    lines = ["## 6. Where this run differs", ""]
    if base is None:
        return lines + ["No training result file.", ""]
    lines.append(
        "One row per entry of `DEVIATIONS` in `project1.dinomaly2_adapter` (rendered unedited, its "
        "single source) and one row per run parameter. Upstream code was not edited or patched. "
        f"Paper: {PAPER_ID}."
    )
    lines.append("")
    rows = []
    for i, d in enumerate(DEVIATIONS, start=1):
        used = d.this_run
        if d.topic in SMOKE_WORDING:
            used += f" **Note:** {SMOKE_WORDING[d.topic]}"
        elif d.topic in NOT_EXERCISED_TOPICS:
            used += f" **Note:** {NOT_EXERCISED_NOTE}"
        rows.append((f"{i}. {d.topic}", d.upstream, used))
    start = len(DEVIATIONS)
    rows += [
        (f"{start + i}. {s}", pub, used)
        for i, (s, pub, used) in enumerate(_run_parameter_rows(base), start=1)
    ]
    lines += _table(["setting", "published [P]", "used"], rows)
    lines.append("")
    v = base.get("versions")
    if v is None:
        return lines
    env_rows = [
        ("Python", UPSTREAM_ENV[0][1], v["python"]),
        ("torch", UPSTREAM_ENV[1][1], v["torch"]),
        ("torchvision", UPSTREAM_ENV[2][1], v["torchvision"]),
        ("numpy", UPSTREAM_ENV[3][1], v["numpy"]),
        ("GPU", UPSTREAM_HARDWARE, f"{v['gpu']} ({st.gib(base['gpu_total_mib']):.1f} GiB)"),
    ]
    lines.append(
        "Environment (ours from the result file [M]; other package versions are in `uv.lock`):"
    )
    lines.append("")
    lines += _table(["item", "upstream [P]", "this run [M]"], env_rows)
    lines.append("")
    lines.append(
        "The README's own caveat (\"Preview version. There might be some bugs, and some config is "
        "not exactly as in the paper.\", `README.md:15`) means upstream's defaults are themselves "
        "unverified against the paper [A]."
    )
    lines.append("")
    return lines


def _section_determinism() -> list[str]:
    return [
        f"## 7. {DETERMINISM_FIELD} [H]",
        "",
        f"**{DETERMINISM_FIELD}** (labelled [H]; a judgement, not a measurement):",
        "",
        DETERMINISM_TEXT,
        "",
        HUMAN_ENTRY,
        "",
    ]


def _section_config_checks(
    results: Sequence[dict],
    *,
    split_seed: int,
    config_dump: dict,
    config_hash: str,
    recorded_hash: str | None,
) -> list[str]:
    base = baseline_run(results)
    lines = ["## 8. Seed and frozen-config checks [M]", ""]
    keys = seed_keys(config_dump)
    hash_text = (
        "not checked (no `configs/round0.sha256`)"
        if recorded_hash is None
        else "equals the recorded frozen hash"
        if config_hash == recorded_hash
        else "**DIFFERS from the recorded frozen hash**"
    )
    lines.append(f"- `config_hash()` of `configs/round0.yaml` is `{config_hash}`: {hash_text}.")
    run_hash = base["config_sha256"] if base else None
    if run_hash is not None:
        lines.append(
            f"- The config hash of the run `{base['run_id']}` "
            f"{'equals' if run_hash == config_hash else '**DIFFERS from**'} the hash of the file."
        )
    lines.append(
        f"- Keys of the frozen config containing `seed`: {', '.join(f'`{k}`' for k in keys) or 'none'}"
        + (
            " (only `split.seed`: no training-seed key)."
            if keys == ["split.seed"]
            else " (**a training-seed key may be part of the hash**)."
        )
    )
    lb = loadback_of(results, base["run_id"]) if base else None
    meta = lb.get("metadata") if lb else None
    if meta:
        seed = meta["seed"]
        lines.append(
            f"- Training seed in `run_metadata.json`: {seed}; `split.seed` in the config: "
            f"{split_seed}; they **{'differ' if seed != split_seed else 'are EQUAL (not allowed)'}**."
        )
    else:
        lines.append(
            f"- `run_metadata.json` was not read back (no load-back record): `split.seed` is "
            f"{split_seed}; the training seed cannot be compared from the metadata."
        )
    lines.append("")
    return lines


def _section_limitations(results: Sequence[dict]) -> list[str]:
    lines = [
        "## 9. Limitations",
        "",
        "- No metric (I-AUROC, AU-PRO, FNR@FPR, P-AP) was computed and no dev or holdout image was "
        "scored; the loss values are training losses, not detection quality.",
        "- One training seed, one run: no variance estimate (section 7).",
        "- The wall-clock cost is an upper bound from Modal list prices, not the bill.",
        "- The checkpoint is on the Volume `project1-runs` only; it is never committed.",
    ]
    base = baseline_run(results)
    if base and base.get("project_git_dirty"):
        lines.append("- The working tree was dirty (tracked files modified) at launch.")
    lines.append("")
    return lines


def _section_reproduce() -> list[str]:
    return [
        "## 10. Reproduce",
        "",
        "```bash",
        "git submodule update --init --recursive",
        f"{TRAIN_COMMAND}   # Windows: PYTHONUTF8=1; GPU, run once; writes {RESULTS_DIR_TEXT}/<run-id>.json",
        f"{LOADBACK_COMMAND}   # GPU, separate job; writes {RESULTS_DIR_TEXT}/<run-id>.loadback.json",
        f"{REGENERATE_COMMAND}   # this whole report",
        "```",
        "",
        "The training job refuses to start without `--seed`, if the config hash or `split.json`'s "
        "hash does not verify, if a training result already exists in the results directory, or if "
        "its worst case would pass the issue cap. A rerun beyond the cap needs the owner's "
        "approval from the reserve, logged in #55.",
        "",
    ]


# =================================================================================================
# entry points
# =================================================================================================


def render_report(
    results: Sequence[dict],
    *,
    split_seed: int,
    config_dump: dict,
    config_hash: str,
    recorded_hash: str | None,
) -> str:
    """The whole report as one string (LF line endings, ends with a newline)."""
    results = sorted(results, key=lambda r: (r["run_id"], r["job"]))
    base = baseline_run(results)
    res_text = base["params"]["resolution"] if base else "?"
    lines = [
        f"# Baseline at {res_text} px: Dinomaly2 multi-class model, trained and saved (task #{ISSUE})",
        "",
        f"<!-- Generated by `{REGENERATE_COMMAND}`; do not edit by hand. -->",
        "",
        "Labels: [P] statement of the Dinomaly2 repo or paper (with its source), [M] our "
        "measurement, [H] hypothesis or judgement, [A] assumption. This report covers training and "
        "saving one checkpoint: no metric was computed and no dev or holdout image was used. "
        "Every number, table and data-dependent sentence below is produced by "
        f"`{REGENERATE_COMMAND}` from the result files in `{RESULTS_DIR_TEXT}/` and the frozen "
        "config; the only hand-written fields are marked [H].",
        "",
    ]
    lines += _section_result(results, split_seed)
    lines += _section_parameters(results)
    lines += _section_loss(results)
    lines += _section_loadback(results)
    lines += _section_spend(results)
    lines += _section_differences(results)
    lines += _section_determinism()
    lines += _section_config_checks(
        results,
        split_seed=split_seed,
        config_dump=config_dump,
        config_hash=config_hash,
        recorded_hash=recorded_hash,
    )
    lines += _section_limitations(results)
    lines += _section_reproduce()
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m project1.baseline_report <results_dir> <report.md>``.

    Writes the report and prints the ledger row text for issue #55 to stdout.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print(
            "usage: python -m project1.baseline_report <results_dir> <report.md>", file=sys.stderr
        )
        return 2
    from project1.config import config_hash, load_config  # pydantic/PyYAML: not at import time

    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "configs" / "round0.yaml")
    sha_file = repo_root / "configs" / "round0.sha256"
    recorded = sha_file.read_text(encoding="utf-8").strip() if sha_file.is_file() else None
    results = st.load_results(Path(args[0]))
    if not results:
        print(f"no result files in {args[0]}", file=sys.stderr)
        return 1
    text = render_report(
        results,
        split_seed=cfg.split.seed,
        config_dump=cfg.model_dump(mode="json"),
        config_hash=config_hash(cfg),
        recorded_hash=recorded,
    )
    out = Path(args[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    sys.stdout.buffer.write(("\n".join(ledger_row_text(results)) + "\n").encode("utf-8"))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
