"""Generate ``reports/smoke_392/report.md`` from the smoke-test result files (task #17).

One command regenerates the whole report (and prints the draft plan rows)::

    uv run python -m project1.smoke_report reports/smoke_392/results reports/smoke_392/report.md

Every result number, table and data-dependent sentence of the report is computed here from the
``*.json`` files written by ``modal_jobs/smoke_392.py``. Conclusions ("L4 is cheaper per step than
T4") are produced conditionally from the numbers, so they flip when the data flips. What cannot be
computed is marked [H] (hypothesis) and kept apart from [M] (measured); [P] is a statement of the
Dinomaly2 repo or paper, quoted with its source; [A] is an assumption.

Parameters (prices, caps, step counts, thresholds) are the named constants below and in
``project1.smoke_test``; the report prints them with their source (section 2). The frozen
resolutions come from the frozen config, read by :func:`main` (the only place that imports
``project1.config``, which needs pydantic and PyYAML); the rest of the module uses the standard
library and ``project1.smoke_test`` and never imports torch. Output is UTF-8 with LF line endings,
has no absolute path and no generation time, and is byte-identical across runs.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from project1 import smoke_test as st
from project1.dinomaly2_adapter import (
    DEVIATIONS,
    LL_RATIO,
    LOSS_RAMP_ITERS,
    SCHEDULE_ITERS,
    WARMUP_STEPS_SKIPPED,
)

# --- commands and locations (printed in the report; relative paths only) ---------------------
RESULTS_DIR_TEXT = "reports/smoke_392/results"
REPORT_PATH_TEXT = "reports/smoke_392/report.md"
REGENERATE_COMMAND = f"uv run python -m project1.smoke_report {RESULTS_DIR_TEXT} {REPORT_PATH_TEXT}"
TABLE_COMMAND = f"uv run python -m project1.smoke_test {RESULTS_DIR_TEXT}"
RUN_COMMAND = "uv run modal run modal_jobs/smoke_392.py --gpu L4 --backbone dinov2reg_vit_small_14"

# --- owner decisions (issue #17, comment of the owner; taken before any dev metric) ----------
DECISION_DATE = "2026-11-25"
ROUND0_BACKBONE = "dinov2reg_vit_small_14"  # D1
ROUND0_STEPS = 10000  # D2: training length of every round-0 model (#20, #23)
SMOKE_GPU = "L4"  # D3: GPU for the smoke resolution (the smallest frozen one)
UPSTREAM_STEPS = SCHEDULE_ITERS  # [P] dinomaly_2D.py:278 `--total_iters` default

# --- budget caps of the later GPU issues (ledger in issue #55) -------------------------------
CAP_SMALLEST_USD = 3.0  # #20: baseline at the smallest frozen resolution
CAP_OTHERS_USD = 15.0  # #23: the other frozen resolutions together

# --- judgement threshold [H] -----------------------------------------------------------------
# A run whose mean data wait exceeds this share of its mean step time is called data-limited.
DATA_WAIT_SHARE_LIMIT = 0.10

# --- upstream facts quoted from the pinned repo [P] ------------------------------------------
UPSTREAM_ENV = (
    ("Python", "3.10 (`README.md:30`)"),
    ("torch", "2.9.0+cu128 (`requirements.txt:20`)"),
    ("torchvision", "0.24.0+cu128 (`requirements.txt:21`)"),
    ("numpy", "2.4.4 (`requirements.txt:5`)"),
)
UPSTREAM_HARDWARE = "NVIDIA GeForce RTX 3090/4090/5090 (`README.md:36`)"
PAPER_ID = "arXiv 2510.17611v2 (read at arxiv.org/html/2510.17611v2 on 2026-11-25)"
PAPER_III_A_QUOTE = "we take a ViT-Base architecture with L=12 layers by default"
PAPER_IV_A_QUOTE = "By default, we used ViT-S/B/L pre-trained with DINOv2-registers"
PAPER_ABLATION_QUOTE = "Training is reduced to 10,000 iterations for efficiency"
PAPER_LR_QUOTE = "cosine anneals to 2e-4 throughout the training"

NOT_EXERCISED = (
    "the large backbone",
    "`--lc` other than 2",
    "`--la 0`",
    "`--ll 0`",
    "`--cr 0`",
    "the periodic evaluation",
    "checkpoint saving",
    "multi-GPU",
    "mixed precision (upstream trains in fp32, as these runs did)",
)


# =================================================================================================
# formatting helpers
# =================================================================================================


def _usd(value: float, digits: int = 3) -> str:
    return f"${value:.{digits}f}"


def _pct(share: float) -> str:
    return f"{100 * share:.1f}%"


def _vn(value: float, digits: int) -> str:
    """Number with a decimal comma (the plan is written in Vietnamese)."""
    return f"{value:.{digits}f}".replace(".", ",")


def _uniq(values: Sequence[object]) -> str:
    """Distinct values in order of first appearance, joined by '; ' (one value: just that)."""
    seen: list[str] = []
    for v in values:
        text = str(v)
        if text not in seen:
            seen.append(text)
    return "; ".join(seen)


def _patch(backbone: str) -> int:
    """Patch size from the repo's backbone name (``dinov2reg_vit_small_14`` -> 14)."""
    return int(backbone.rsplit("_", 1)[-1])


def _size_letter(backbone: str) -> str:
    return backbone.split("_")[-2][0].upper()


def _vit(backbone: str) -> str:
    """``ViT-S/14`` style label (plus 'reg' for the DINOv2-with-registers weights)."""
    return f"ViT-{_size_letter(backbone)}/{_patch(backbone)}" + (
        " reg" if "reg" in backbone else ""
    )


def tokens_per_image(resolution: int, patch: int) -> int:
    """Number of patch tokens of a square image: ``(resolution / patch) ** 2``."""
    if resolution % patch:
        raise ValueError(f"resolution {resolution} is not a multiple of the patch size {patch}")
    return (resolution // patch) ** 2


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


# =================================================================================================
# computations (pure; tested with hand-computed synthetic results)
# =================================================================================================


def cost_per_step(step_seconds: float, gpu: str) -> float:
    """USD of one training step: ``step_seconds * price_per_second(gpu)`` (GPU + CPU + memory)."""
    return step_seconds * st.price_per_second(gpu)


def project_cost(
    *, base_step_seconds: float, base_tokens: int, tokens: int, steps: int, gpu: str
) -> dict:
    """[H] Cost of ``steps`` training steps at ``tokens`` patch tokens per image.

    Assumes the time of a step is linear in the number of patch tokens, so
    ``step_seconds = base_step_seconds * tokens / base_tokens``; model loading and inference are not
    included. Returns ``step_seconds``, ``seconds``, ``gpu_hours`` and ``usd``.
    """
    step_seconds = base_step_seconds * tokens / base_tokens
    seconds = step_seconds * steps
    return {
        "step_seconds": step_seconds,
        "seconds": seconds,
        "gpu_hours": seconds / 3600,
        "usd": seconds * st.price_per_second(gpu),
    }


def spend_totals(results: Sequence[dict]) -> dict:
    """Totals over all result records, from the raw numbers (never from rounded table cells).

    ``in_container_usd`` and ``gpu_hours`` skip records whose in-container time is unknown
    (``None``, a run whose remote call raised); ``n_unknown`` counts them.
    """
    known = [r for r in results if r.get("seconds") is not None]
    return {
        "n_runs": len(results),
        "n_ok": sum(1 for r in results if r.get("ok")),
        "n_unknown": len(results) - len(known),
        "in_container_usd": sum(r["cost_usd_in_container"] for r in known),
        "gpu_hours": sum(r["gpu_hours"] for r in known),
        "upper_usd": sum(float(r.get("cost_usd_upper") or 0.0) for r in results),
        "share_of_cap": sum(float(r.get("cost_usd_upper") or 0.0) for r in results)
        / st.ISSUE_CAP_USD,
    }


def latest_by_key(results: Sequence[dict]) -> dict[tuple[str, str], dict]:
    """The latest successful run (by run id) of each ``(gpu, backbone)`` pair."""
    out: dict[tuple[str, str], dict] = {}
    for r in sorted((r for r in results if r.get("ok")), key=lambda r: r["run_id"]):
        out[(r["gpu"], r["backbone"])] = r
    return out


def _step(r: dict) -> float:
    return r["train"]["step_seconds"]["median"]


def _comparator(a: float, b: float, lower: str, higher: str, equal: str) -> str:
    return lower if a < b else higher if a > b else equal


def compare_gpus(a: dict, b: dict) -> str:
    """One generated sentence comparing two runs of the same backbone on two GPUs."""
    ta, tb = _step(a), _step(b)
    ca, cb = cost_per_step(ta, a["gpu"]), cost_per_step(tb, b["gpu"])
    speed = _comparator(ta, tb, "faster", "slower", "as fast")
    cost = _comparator(ca, cb, "cheaper", "more expensive", "as expensive")
    return (
        f"{_vit(a['backbone'])}: {a['gpu']} is {speed} than {b['gpu']} "
        f"({ta:.3f} s vs {tb:.3f} s per step, {max(ta, tb) / min(ta, tb):.2f}x) and "
        f"{cost} per step ({_usd(ca, 6)} vs {_usd(cb, 6)}, {max(ca, cb) / min(ca, cb):.2f}x)."
    )


def compare_backbones(small: dict, big: dict) -> str:
    """One generated sentence comparing two backbones on the same GPU (``small`` is the lighter)."""
    t_ratio = _step(big) / _step(small)
    m_ratio = big["train"]["peak_alloc_mib"] / small["train"]["peak_alloc_mib"]
    p_ratio = big["model"]["trainable_params"] / small["model"]["trainable_params"]
    return (
        f"On {small['gpu']}, {_vit(big['backbone'])} takes {t_ratio:.2f}x the step time of "
        f"{_vit(small['backbone'])}, {m_ratio:.2f}x the peak allocated VRAM and has "
        f"{p_ratio:.2f}x the trained parameters."
    )


# =================================================================================================
# report sections
# =================================================================================================


def _section_result(results: Sequence[dict], recorded_sha: str | None) -> list[str]:
    ok = [r for r in results if r.get("ok")]
    failed = [r for r in results if not r.get("ok")]
    lines = ["## 1. Result [M]", ""]
    lines.append(
        f"{len(ok)} of {len(results)} runs completed ok (loss finite at every step, every dev "
        "output finite with the expected map shape, no holdout access)."
    )
    if failed:
        lines.append("")
        lines.append(f"**{len(failed)} run(s) did not complete:**")
        for r in failed:
            lines.append(
                f"- `{r['run_id']}`: {'; '.join(r.get('problems') or ['no reason recorded'])}"
            )
    else:
        lines.append("Failures: none.")
    lines.append("")
    if not ok:
        return lines + ["No successful run: no measurement can be reported.", ""]

    holdout = [r.get("holdout_log_exists") for r in ok]
    holdout_text = (
        "0 (no holdout access log existed after any run)"
        if all(h is False for h in holdout)
        else "**a holdout access log existed after at least one run**"
    )
    if recorded_sha is None:
        cfg_check = "not checked against `configs/round0.sha256`"
    elif {r["config_sha256"] for r in ok} == {recorded_sha}:
        cfg_check = "equals the content of `configs/round0.sha256`"
    else:
        cfg_check = "**differs from `configs/round0.sha256`**"
    rows = [
        ("Training steps", _uniq([r["train"]["steps"] for r in ok])),
        ("Batch size", _uniq([r["train"]["batch_size"] for r in ok])),
        (
            "Training images (all good images of the three Casting classes)",
            _uniq([r["data"]["train_images"] for r in ok]),
        ),
        (
            "Epochs (steps x batch / training images)",
            _uniq(
                [
                    f"{r['train']['steps'] * r['train']['batch_size'] / r['data']['train_images']:.2f}"
                    for r in ok
                ]
            ),
        ),
        ("Resolution (px)", _uniq([r["data"]["resolution"] for r in ok])),
        (
            "Patch tokens per image",
            _uniq([tokens_per_image(r["data"]["resolution"], _patch(r["backbone"])) for r in ok]),
        ),
        (
            "Dev images used for inference",
            _uniq(
                [
                    f"{r['data']['dev_images_used']} of {r['data']['dev_images_total']} "
                    f"(the first {r['data']['dev_per_class_label']} by id of each class x "
                    "{good, defective})"
                    for r in ok
                ]
            ),
        ),
        (
            "Training seed (a per-run parameter, outside the config hash)",
            _uniq([r["params"]["seed"] for r in ok]),
        ),
        ("Frozen config sha256", f"`{_uniq([r['config_sha256'] for r in ok])}` ({cfg_check})"),
        ("`split.json` file sha256", f"`{_uniq([r['split_file_sha256'] for r in ok])}`"),
        (
            "Split document hash (inside `split.json`)",
            f"`{_uniq([r['data']['split_sha256'] for r in ok])}`",
        ),
        ("Dinomaly2 submodule commit", f"`{_uniq([r['submodule_commit'] for r in ok])}`"),
        ("Holdout opens", holdout_text),
        ("Checkpoint", "none saved (smoke test)"),
        (
            "Logging",
            f"{_uniq([r['mlflow'] for r in ok])}; results are the JSON files in "
            f"`{RESULTS_DIR_TEXT}/` and this report",
        ),
    ]
    lines += _table(["item", "value"], rows)
    lines.append("")
    return lines


def _section_parameters(results: Sequence[dict]) -> list[str]:
    gpus = sorted({r["gpu"] for r in results})
    rows = [
        (f"GPU price, {g} (USD/s)", f"{st.GPU_USD_PER_SECOND[g]}", st.PRICE_SOURCE) for g in gpus
    ]
    rows += [
        ("CPU price (USD per core-second)", f"{st.CPU_USD_PER_CORE_SECOND}", st.PRICE_SOURCE),
        ("Memory price (USD per GiB-second)", f"{st.MEM_USD_PER_GIB_SECOND}", st.PRICE_SOURCE),
        (
            "Reserved CPU cores / memory (GiB)",
            f"{st.CPU_CORES:g} / {st.MEMORY_GIB}",
            "`project1.smoke_test` (`cpu=`, `memory=` of the job)",
        ),
        ("Cap of issue #17 (USD)", f"{st.ISSUE_CAP_USD:.2f}", "issue #17, Constraints"),
        (
            "Planned jobs / share of the cap per job (USD)",
            f"{st.PLANNED_JOBS} / {st.SHARE_USD:.2f}",
            "`project1.smoke_test`: cap / planned jobs",
        ),
        ("Timeout ceiling (s)", str(st.TIMEOUT_CEILING_S), "`project1.smoke_test`"),
        (
            "Warm-up steps excluded from step timing",
            str(WARMUP_STEPS_SKIPPED),
            "`project1.dinomaly2_adapter`",
        ),
        (
            "Upstream training length (steps)",
            str(UPSTREAM_STEPS),
            "[P] `dinomaly_2D.py:278` `--total_iters`",
        ),
        (
            "Round-0 training length (steps)",
            str(ROUND0_STEPS),
            f"owner decision D2, {DECISION_DATE}",
        ),
        ("Round-0 backbone", f"`{ROUND0_BACKBONE}`", f"owner decision D1, {DECISION_DATE}"),
        ("GPU for the smoke resolution", SMOKE_GPU, f"owner decision D3, {DECISION_DATE}"),
        (
            "Cap of #20, smallest frozen resolution (USD)",
            f"{CAP_SMALLEST_USD:.2f}",
            "ledger in issue #55",
        ),
        (
            "Cap of #23, the other frozen resolutions together (USD)",
            f"{CAP_OTHERS_USD:.2f}",
            "ledger in issue #55",
        ),
        (
            "Data-limited if mean data wait exceeds this share of the mean step",
            _pct(DATA_WAIT_SHARE_LIMIT),
            "[H] judgement threshold chosen for this report",
        ),
    ]
    lines = ["## 2. Parameters", ""]
    lines += _table(["parameter", "value", "source"], rows)
    lines.append("")
    return lines


def _section_measurements(results: Sequence[dict]) -> list[str]:
    ok = [r for r in sorted(results, key=lambda r: r["run_id"]) if r.get("ok")]
    lines = ["## 3. Measurements [M]", ""]
    if not ok:
        return lines + ["No successful run.", ""]
    lines.append(f"Generated by `{TABLE_COMMAND}`; the table below is its output, unedited.")
    lines.append("")
    lines += st.render_results_table(results).splitlines()
    lines.append("")
    lines.append(
        '- **Seconds per step**: from "batch on hand" to "weights updated and GPU idle"; the '
        f"first {WARMUP_STEPS_SKIPPED} steps are excluded as warm-up."
    )
    lines.append("- **Data wait**: time spent waiting for the next batch from the loader.")
    lines.append(
        "- **Peak VRAM**: `torch.cuda.max_memory_allocated` (reserved = what the caching "
        "allocator holds); inference peak is after the training state was freed, batch 1."
    )
    lines.append(
        "- **Inference seconds per image**: forward pass, anomaly map, blur and score of one image "
        "already on the GPU, after one warm-up call; reading the file is not included."
    )
    lines.append(
        "- **GPU-h and cost**: in-container time (model load, training, inference) and the Modal "
        "bill estimate of the GPU plus the reserved CPU and memory at the prices of section 2; "
        '"in-container" is the lower bound, "wall" (cold start and result transfer included) '
        "the upper bound. Image build time is not counted."
    )
    lines.append("")
    lines.append("Further numbers from the same files:")
    lines.append("")
    rows = []
    for r in ok:
        t, inf = r["train"], r["inference"]
        steps = t["steps"]
        p_last = min(LL_RATIO * (steps - 1) / LOSS_RAMP_ITERS, LL_RATIO)
        mean_step = t["step_seconds"]["mean"]
        wait = t["data_wait_seconds"]
        share = wait["mean"] / mean_step
        rows.append(
            (
                r["run_id"],
                f"{st.gib(r['gpu_total_mib']):.2f}",
                f"{st.gib(t['peak_alloc_mib']):.2f} ({_pct(t['peak_alloc_mib'] / r['gpu_total_mib'])})",
                f"{t['n_trainable_params']:,} / {t['n_encoder_params']:,}",
                f"{t['losses'][0]:.4f} / {t['losses'][-1]:.4f} / {min(t['losses']):.4f}",
                "yes" if t["loss_all_finite"] else "**NO**",
                f"{wait['mean']:.4f} / {wait['p90']:.4f}",
                f"{_pct(share)} ({'data-limited' if share > DATA_WAIT_SHARE_LIMIT else 'GPU-bound'})",
                f"{p_last:.4f}",
                f"{inf['n_images']} / {'yes' if inf['map_shapes_ok'] else '**NO**'} / "
                f"{'yes' if inf['outputs_all_finite'] else '**NO**'}",
            )
        )
    lines += _table(
        [
            "run id",
            "GPU memory (GiB)",
            "peak train allocated, GiB (share of GPU memory)",
            "trained / frozen parameters",
            "loss: first / last / min",
            "all losses finite",
            "data wait s/step: mean / p90",
            "mean data wait / mean step",
            "loose-loss share `p` at the last step",
            "inference: images / expected map shape / all finite",
        ],
        rows,
    )
    lines.append("")
    lines.append(
        "Loss values show finiteness only; a few hundred steps say nothing about convergence or "
        "detection quality."
    )
    lines.append("")
    return lines


def _section_spend(results: Sequence[dict]) -> list[str]:
    totals = spend_totals(results)
    lines = ["## 4. Spend [M]", ""]
    rows = []
    for r in sorted(results, key=lambda r: r["run_id"]):
        sec = r.get("seconds")
        rows.append(
            (
                r["run_id"],
                "ok" if r.get("ok") else "failed",
                "unknown" if sec is None else f"{sec:.1f}",
                "unknown" if sec is None else f"{r['gpu_hours']:.4f}",
                "unknown" if sec is None else _usd(r["cost_usd_in_container"], 4),
                f"{r['wall_seconds']:.1f}",
                _usd(r["cost_usd_upper"], 4),
                f"{r['timeout_seconds']}",
            )
        )
    lines += _table(
        [
            "run id",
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
    lines.append(
        f"**Total of issue #17** ({totals['n_runs']} job(s), computed from the unrounded values "
        f"in the result files): {_usd(totals['in_container_usd'], 4)} in-container, "
        f"{_usd(totals['upper_usd'], 4)} upper bound, {totals['gpu_hours']:.4f} GPU-h in-container"
        + (
            f" (not counting {totals['n_unknown']} run(s) with no in-container time)"
            if totals["n_unknown"]
            else ""
        )
        + f". The upper bound is {_pct(totals['share_of_cap'])} of the {_usd(st.ISSUE_CAP_USD, 2)} "
        f"cap of this issue ({'within the cap' if totals['upper_usd'] <= st.ISSUE_CAP_USD else '**OVER THE CAP**'})."
    )
    longest = max(results, key=lambda r: r["wall_seconds"] / r["timeout_seconds"])
    lines.append("")
    lines.append(
        f"Longest job relative to its timeout: `{longest['run_id']}`, {longest['wall_seconds']:.1f} s "
        f"of {longest['timeout_seconds']} s ({_pct(longest['wall_seconds'] / longest['timeout_seconds'])})."
    )
    lines.append("")
    return lines


def _section_comparisons(results: Sequence[dict]) -> list[str]:
    runs = latest_by_key(results)
    lines = ["## 5. Comparisons [M]", ""]
    if not runs:
        return lines + ["No successful run.", ""]
    counts: dict[tuple[str, str], int] = {}
    for r in results:
        if r.get("ok"):
            counts[(r["gpu"], r["backbone"])] = counts.get((r["gpu"], r["backbone"]), 0) + 1
    rows = [
        (
            r["gpu"],
            _vit(r["backbone"]),
            f"{_step(r):.3f}",
            _usd(cost_per_step(_step(r), r["gpu"]), 6),
            counts[key],
        )
        for key, r in sorted(runs.items())
    ]
    lines += _table(["GPU", "backbone", "median s/step", "USD per step", "runs of this pair"], rows)
    lines.append("")
    lines.append(
        "USD per step = median step seconds x (GPU + reserved CPU + memory price per second). "
        "When a pair has more than one run, the latest is used."
    )
    lines.append("")
    backbones = sorted({b for _, b in runs})
    gpus = sorted({g for g, _ in runs})
    for b in backbones:
        pair = [runs[(g, b)] for g in gpus if (g, b) in runs]
        for i in range(len(pair)):
            for j in range(i + 1, len(pair)):
                lines.append(f"- {compare_gpus(pair[i], pair[j])}")
    for g in gpus:
        ordered = sorted(
            (runs[(g, b)] for b in backbones if (g, b) in runs),
            key=lambda r: r["model"]["trainable_params"],
        )
        for bigger in ordered[1:]:
            lines.append(f"- {compare_backbones(ordered[0], bigger)}")
    lines.append("")
    spreads = []
    for b in backbones:
        peaks = [runs[(g, b)]["train"]["peak_alloc_mib"] for g in gpus if (g, b) in runs]
        if len(peaks) > 1:
            spreads.append((max(peaks) - min(peaks)) / min(peaks))
    if spreads:
        lines.append(
            "Peak allocated training VRAM of the same backbone differs by at most "
            f"{_pct(max(spreads))} between GPUs."
        )
    lines.append("")
    return lines


def _section_decisions(results: Sequence[dict]) -> list[str]:
    runs = latest_by_key(results)
    lines = [f"## 6. Owner decisions ({DECISION_DATE}, before any dev metric was computed)", ""]
    lines.append(
        "These are decisions of the project owner, recorded here; this report only supplies the "
        "numbers around them."
    )
    lines.append("")
    rows = [
        (
            "D1",
            f"Round-0 backbone = {_vit(ROUND0_BACKBONE)} (`{ROUND0_BACKBONE}`).",
            "decided (O4)",
        ),
        (
            "D2",
            f"Round-0 training length = {ROUND0_STEPS} steps at every resolution (#20, #23).",
            "decided",
        ),
        (
            "D3",
            f"GPU for the smallest frozen resolution = {SMOKE_GPU}. The GPU for the larger "
            "resolutions is decided after #18.",
            "decided for the smallest resolution; **open** for the others",
        ),
        (
            "-",
            "Post-processing of the anomaly maps (resize and blur) before #21.",
            "**not decided**",
        ),
    ]
    lines += _table(["id", "decision", "status"], rows)
    lines.append("")
    lines.append(
        f"- **D1 and the repo.** {_vit(ROUND0_BACKBONE)} is the repo's default [P] "
        "(`dinomaly_2D.py:261`, `--backbone`)."
    )
    lines.append(
        f'- **D1 and the paper.** [P] {PAPER_ID}: section III-A says "{PAPER_III_A_QUOTE}" '
        "(citation marker omitted) and section IV-A (Implementation Details) says "
        f'"{PAPER_IV_A_QUOTE}". Verified in the paper text. The paper therefore names ViT-Base '
        "as the example default of its framework description and lists ViT-S/B/L as the "
        "encoders it used; the choice of ViT-S is the repo default, not the paper's III-A default."
    )
    lines.append(
        f"- **D2 and upstream.** [P] The repo default is {UPSTREAM_STEPS} steps "
        f"(`dinomaly_2D.py:278`), so {ROUND0_STEPS} steps is a deviation and is listed as such in "
        f"section 8. The paper also states, in an ablation table caption (section IV), "
        f'"{PAPER_ABLATION_QUOTE}" (ViT-B); that is a precedent for shorter training in '
        "ablations, not a statement about the main results."
    )
    lines.append(
        "- **Learning-rate schedule (open question, not decided here).** [P] The paper says the "
        f'rate warms up for 100 iterations and "{PAPER_LR_QUOTE}" (section IV-A), while the repo '
        "default `--lr_decay_ratio 1.0` keeps it constant after the warm-up "
        f"(`dinomaly_2D.py:279`). The smoke runs follow the repo. Which one round 0 follows at "
        f"{ROUND0_STEPS} steps is for the owner and #20 to settle."
    )
    small_l4 = runs.get((SMOKE_GPU, ROUND0_BACKBONE))
    others = [r for (g, b), r in sorted(runs.items()) if b == ROUND0_BACKBONE and g != SMOKE_GPU]
    if small_l4 and others:
        lines.append("")
        lines.append("Measurements bearing on D3 [M]:")
        lines.append("")
        for o in others:
            lines.append(f"- {compare_gpus(small_l4, o)}")
    elif small_l4:
        lines.append("")
        lines.append(
            f"Only {SMOKE_GPU} was measured for {_vit(ROUND0_BACKBONE)}; no GPU comparison."
        )
    else:
        lines.append("")
        lines.append(f"No successful run of {_vit(ROUND0_BACKBONE)} on {SMOKE_GPU}.")
    lines.append("")
    return lines


def projection_table(base: dict, resolutions: Sequence[int]) -> dict:
    """[H] Projected cost per resolution for ``ROUND0_STEPS`` and ``UPSTREAM_STEPS`` steps.

    ``base`` is the measured run (smallest resolution); the other resolutions assume time linear
    in the number of patch tokens. Returns ``rows`` (one dict per resolution, ascending) and the
    sums for the caps: ``smallest`` and ``others`` hold ``{steps: usd}``.
    """
    patch = _patch(base["backbone"])
    base_res = base["data"]["resolution"]
    base_tokens = tokens_per_image(base_res, patch)
    rows = []
    for res in sorted(resolutions):
        tokens = tokens_per_image(res, patch)
        per_steps = {
            steps: project_cost(
                base_step_seconds=_step(base),
                base_tokens=base_tokens,
                tokens=tokens,
                steps=steps,
                gpu=base["gpu"],
            )
            for steps in (ROUND0_STEPS, UPSTREAM_STEPS)
        }
        rows.append({"resolution": res, "tokens": tokens, "per_steps": per_steps})
    smallest = rows[0]
    others = rows[1:]
    return {
        "rows": rows,
        "smallest": {s: smallest["per_steps"][s]["usd"] for s in (ROUND0_STEPS, UPSTREAM_STEPS)},
        "others": {
            s: sum(r["per_steps"][s]["usd"] for r in others) for s in (ROUND0_STEPS, UPSTREAM_STEPS)
        },
    }


def _verdict(usd: float, cap: float) -> str:
    return (
        f"{_usd(usd, 2)} is within the {_usd(cap, 2)} cap (margin {_usd(cap - usd, 2)})"
        if usd <= cap
        else f"{_usd(usd, 2)} **EXCEEDS** the {_usd(cap, 2)} cap (by {_usd(usd - cap, 2)})"
    )


def _projection_base(results: Sequence[dict], resolutions: Sequence[int]) -> dict | None:
    base = latest_by_key(results).get((SMOKE_GPU, ROUND0_BACKBONE))
    if base is None or base["data"]["resolution"] != min(resolutions):
        return None
    return base


def _section_projection(results: Sequence[dict], resolutions: Sequence[int]) -> list[str]:
    lines = [
        f"## 7. [H] Projected cost of the round-0 trainings ({SMOKE_GPU}, {_vit(ROUND0_BACKBONE)})",
        "",
    ]
    base = _projection_base(results, resolutions)
    if base is None:
        return lines + [
            f"Not generated: there is no successful run of {_vit(ROUND0_BACKBONE)} on {SMOKE_GPU} "
            "at the smallest frozen resolution.",
            "",
        ]
    proj = projection_table(base, resolutions)
    lines.append(
        "**Nothing is measured at the larger resolutions yet** (#18 measures them). Every number "
        "in this section is a hypothesis [H] built from one measured value, the median step time "
        f"of `{base['run_id']}` ({_step(base):.3f} s at {base['data']['resolution']} px), under "
        "these assumptions:"
    )
    lines.append("")
    lines.append(
        "- the time of a step is **linear in the number of patch tokens** (encoder "
        "self-attention is quadratic in the token count, so the real time may be higher);"
    )
    lines.append(
        f"- the same batch size ({base['train']['batch_size']}), GPU and code path; "
        "model loading and inference are not included;"
    )
    lines.append(
        f"- the price per second of section 2 for {SMOKE_GPU} (GPU + reserved CPU and memory)."
    )
    lines.append("")
    rows = []
    for r in proj["rows"]:
        a, b = r["per_steps"][ROUND0_STEPS], r["per_steps"][UPSTREAM_STEPS]
        measured = r["resolution"] == base["data"]["resolution"]
        rows.append(
            (
                r["resolution"] if not measured else f"{r['resolution']} (base measured)",
                r["tokens"],
                f"{a['step_seconds']:.3f}",
                f"{a['gpu_hours']:.2f} / {_usd(a['usd'], 2)}",
                f"{b['gpu_hours']:.2f} / {_usd(b['usd'], 2)}",
            )
        )
    lines += _table(
        [
            "resolution (px)",
            "patch tokens",
            "step seconds [H]",
            f"{ROUND0_STEPS} steps: GPU-h / USD",
            f"{UPSTREAM_STEPS} steps: GPU-h / USD",
        ],
        rows,
    )
    lines.append("")
    first, rest = proj["rows"][0]["resolution"], [r["resolution"] for r in proj["rows"][1:]]
    rest_text = " + ".join(str(x) for x in rest) if rest else "(none)"
    for steps in (ROUND0_STEPS, UPSTREAM_STEPS):
        lines.append(
            f"- **{steps} steps.** #20 ({first} px): {_verdict(proj['smallest'][steps], CAP_SMALLEST_USD)}. "
            f"#23 ({rest_text} px together): {_verdict(proj['others'][steps], CAP_OTHERS_USD)}."
        )
    lines.append("")
    exceeded = (
        proj["smallest"][ROUND0_STEPS] > CAP_SMALLEST_USD
        or proj["others"][ROUND0_STEPS] > CAP_OTHERS_USD
    )
    if exceeded:
        lines.append(
            f"At {ROUND0_STEPS} steps at least one cap is exceeded under these assumptions: per "
            "D2, stop and revisit before any dev score is seen."
        )
    else:
        lines.append(
            f"At {ROUND0_STEPS} steps both caps hold under these assumptions. If #18 measures a "
            "step time that makes a cap exceeded, D2 says: stop and revisit before any dev score "
            "is seen."
        )
    lines.append("")
    return lines


def _section_differences(results: Sequence[dict]) -> list[str]:
    ok = [r for r in results if r.get("ok")]
    lines = ["## 8. Where this run differs from the Dinomaly2 README / paper", ""]
    lines.append(
        "The list below is rendered from `DEVIATIONS` in `project1.dinomaly2_adapter` (its single "
        "source). Upstream code was not edited or patched."
    )
    lines.append("")
    rows = [(i, d.topic, d.upstream, d.this_run) for i, d in enumerate(DEVIATIONS, start=1)]
    lines += _table(["#", "topic", "upstream [P]", "this run"], rows)
    lines.append("")
    if ok:
        gpus = _uniq(sorted({f"{r['gpu']} ({st.gib(r['gpu_total_mib']):.1f} GiB)" for r in ok}))
        env_rows = [
            ("Python", UPSTREAM_ENV[0][1], _uniq([r["versions"]["python"] for r in ok])),
            ("torch", UPSTREAM_ENV[1][1], _uniq([r["versions"]["torch"] for r in ok])),
            ("torchvision", UPSTREAM_ENV[2][1], _uniq([r["versions"]["torchvision"] for r in ok])),
            ("numpy", UPSTREAM_ENV[3][1], _uniq([r["versions"]["numpy"] for r in ok])),
            ("GPU", UPSTREAM_HARDWARE, gpus),
        ]
        lines.append(
            "Environment (ours from the result files [M]; other package versions are in `uv.lock`):"
        )
        lines.append("")
        lines += _table(["item", "upstream [P]", "this run [M]"], env_rows)
        lines.append("")
        lines.append(
            f"Resolutions other than {_uniq([r['data']['resolution'] for r in ok])} px "
            "were not exercised."
        )
    lines.append("")
    lines.append("Code paths not exercised: " + ", ".join(NOT_EXERCISED) + ".")
    lines.append("")
    lines.append(
        "The README's own caveat (\"Preview version. There might be some bugs, and some config is "
        "not exactly as in the paper.\", `README.md:15`) means upstream's defaults are themselves "
        "unverified against the paper [A]; reproducing training (#20) is where that would show."
    )
    lines.append("")
    return lines


def _section_limitations(results: Sequence[dict]) -> list[str]:
    lines = ["## 9. Limitations and what was not run", ""]
    missing = [r["run_id"] for r in results if "project_git_commit" not in r]
    if missing:
        lines.append(
            f"- **The project git commit is not recorded** in {len(missing)} of {len(results)} "
            "result files (`" + "`, `".join(missing) + "`): these runs were made before the job "
            "recorded it, and the job code changed after them (see the next point). The commit "
            "is therefore **unknown and was not guessed**; the Dinomaly2 submodule commit and the "
            "config and split hashes are recorded."
        )
    dirty = [r["run_id"] for r in results if r.get("project_git_dirty")]
    if dirty:
        lines.append(
            "- The working tree was dirty (tracked files modified) at launch for: `"
            + "`, `".join(dirty)
            + "`."
        )
    lines.append(
        "- **Not run on Modal:** the later changes to the job (a result file is written and the "
        "exit code is non-zero when the remote call raises or times out; the project git commit "
        "and a dirty flag are recorded; the smoke resolution is the smallest entry of the frozen "
        "`resolutions`; `timeout_for` rejects a budget share below one second) are covered by CPU "
        "tests (`tests/test_smoke_test.py`) only. No `modal` command was run for them and no "
        "GPU time was spent."
    )
    lines.append(
        "- Not measured: the large backbone, any GPU other than those in section 3, and every "
        "resolution other than the smoke resolution (#18)."
    )
    lines.append("- Results are not in MLflow (#19 is not done).")
    lines.append("")
    return lines


def _section_reproduce() -> list[str]:
    return [
        "## 10. Reproduce",
        "",
        "```bash",
        "git submodule update --init --recursive",
        f"{RUN_COMMAND}   # Windows: PYTHONUTF8=1; one job; writes {RESULTS_DIR_TEXT}/<run-id>.json",
        f"{TABLE_COMMAND}   # the table of section 3",
        f"{REGENERATE_COMMAND}   # this whole report",
        "```",
        "",
        "`--gpu` is `T4` or `L4`, `--backbone` is `dinov2reg_vit_small_14` or "
        "`dinov2reg_vit_base_14`. The job refuses to start if the submodule is not pinned and clean, "
        "`configs/round0.yaml` no longer matches its hash, or the spend recorded in the result "
        "files plus this job's worst case would exceed the issue cap. A rerun beyond the cap needs "
        "the owner's approval from the reserve, logged in #55.",
        "",
    ]


# =================================================================================================
# draft plan rows (Vietnamese)
# =================================================================================================


def plan_rows(results: Sequence[dict], resolutions: Sequence[int]) -> list[str] | None:
    """Draft rows for ``_docs/plan.md`` in Vietnamese: the O4 row (section 12) and the D1, D2, D3
    rows (section 14), in the plan's table format. ``None`` when the needed measurements are
    missing. The numbers are the generated ones of this report.
    """
    runs = latest_by_key(results)
    base = _projection_base(results, resolutions)
    if base is None:
        return None
    big = next(
        (r for (g, b), r in sorted(runs.items()) if g == SMOKE_GPU and b != ROUND0_BACKBONE), None
    )
    other_gpu = next(
        (r for (g, b), r in sorted(runs.items()) if b == ROUND0_BACKBONE and g != SMOKE_GPU), None
    )
    res0 = base["data"]["resolution"]
    proj = projection_table(base, resolutions)
    small = _vit(ROUND0_BACKBONE)
    meas = f"{_vn(_step(base), 3)} s/bước, {_vn(st.gib(base['train']['peak_alloc_mib']), 2)} GiB VRAM đỉnh"
    big_text = (
        f"; {_vit(big['backbone'])}: {_vn(_step(big), 3)} s/bước, "
        f"{_vn(st.gib(big['train']['peak_alloc_mib']), 2)} GiB"
        if big
        else ""
    )
    o4 = (
        f"| **O4** | Backbone cho vòng 0 | **{small}** (`{ROUND0_BACKBONE}`), trùng mặc định của repo "
        f"Dinomaly2. Số đo ở {res0}px trên {SMOKE_GPU} (#17, [M]): {small}: {meas}{big_text}. "
        "Chưa có số đo chất lượng phát hiện, nên đây là quyết định về chi phí; ViT-B có thể được "
        f"đăng ký sau như một giả thuyết kaizen | **Đã chốt {DECISION_DATE}** (mục 14) |"
    )
    d1 = (
        f"| {DECISION_DATE} | **O4 chốt: backbone vòng 0 = {small}** (`{ROUND0_BACKBONE}`). Trùng mặc "
        "định của repo (`--backbone`); không trùng ví dụ mặc định ViT-Base ở mục III-A của bài báo "
        "(arXiv 2510.17611v2), trong khi mục IV-A nêu ViT-S/B/L đều được dùng. Số đo ở "
        f"{res0}px trên {SMOKE_GPU} (#17, [M]): {small}: {meas}{big_text}. Không có số đo chất lượng "
        "phát hiện | Quyết định của chủ dự án (owner decision), lấy trước khi tính bất kỳ chỉ số dev "
        "nào |"
    )
    s_a, s_b = proj["smallest"][ROUND0_STEPS], proj["smallest"][UPSTREAM_STEPS]
    o_a, o_b = proj["others"][ROUND0_STEPS], proj["others"][UPSTREAM_STEPS]
    d2 = (
        f"| {DECISION_DATE} | **Độ dài huấn luyện vòng 0 = {ROUND0_STEPS} bước**, như nhau ở cả ba độ "
        f"phân giải (#20, #23). Mặc định của repo là {UPSTREAM_STEPS} bước (`--total_iters`) [P], nên "
        "đây là **một khác biệt so với repo** và phải ghi trong báo cáo của #20 và #23. Ước lượng "
        f"chi phí [H] ({SMOKE_GPU}, {small}, thời gian mỗi bước tuyến tính theo số token, chưa đo ở "
        f"độ phân giải lớn): {res0}px {_vn(s_a, 2)} USD ở {ROUND0_STEPS} bước ({_vn(s_b, 2)} USD ở "
        f"{UPSTREAM_STEPS} bước) so với trần #20 là {_vn(CAP_SMALLEST_USD, 0)} USD; các độ phân giải "
        f"còn lại cộng lại {_vn(o_a, 2)} USD ở {ROUND0_STEPS} bước ({_vn(o_b, 2)} USD ở "
        f"{UPSTREAM_STEPS} bước) so với trần #23 là {_vn(CAP_OTHERS_USD, 0)} USD. Nếu #18 cho thấy các "
        "trần bị vượt thì **dừng và xem lại trước khi thấy bất kỳ điểm dev nào** | Quyết định của chủ "
        "dự án (owner decision); các con số chi phí là ước lượng [H] của ta |"
    )
    if other_gpu:
        ta, tb = _step(base), _step(other_gpu)
        ca, cb = cost_per_step(ta, base["gpu"]), cost_per_step(tb, other_gpu["gpu"])
        d3_meas = (
            f" Số đo {small} ở {res0}px (#17, [M]): {base['gpu']} {_vn(ta, 3)} s/bước, "
            f"{_vn(ca, 6)} USD/bước; {other_gpu['gpu']} {_vn(tb, 3)} s/bước, {_vn(cb, 6)} USD/bước."
        )
    else:
        d3_meas = ""
    d3 = (
        f"| {DECISION_DATE} | **GPU cho {res0}px = {SMOKE_GPU}.** GPU cho các độ phân giải lớn hơn "
        f"({', '.join(str(r) for r in sorted(resolutions)[1:])}px) chốt sau #18.{d3_meas} | Quyết "
        "định của chủ dự án (owner decision) |"
    )
    return [o4, d1, d2, d3]


def _section_plan_rows(results: Sequence[dict], resolutions: Sequence[int]) -> list[str]:
    rows = plan_rows(results, resolutions)
    lines = ["## 11. Draft plan rows (Vietnamese)", ""]
    if rows is None:
        return lines + ["Not generated: the needed measurements are missing.", ""]
    lines.append(
        "Generated by this script for `_docs/plan.md`: the first row replaces the O4 row of "
        "section 12; the other three are appended to the table of section 14."
    )
    lines.append("")
    lines.append("```text")
    lines += rows
    lines.append("```")
    lines.append("")
    return lines


# =================================================================================================
# entry points
# =================================================================================================


def render_report(
    results: Sequence[dict],
    *,
    resolutions: Sequence[int],
    recorded_config_sha256: str | None = None,
) -> str:
    """The whole report as one string (LF line endings, ends with a newline)."""
    results = sorted(results, key=lambda r: r["run_id"])
    ok = [r for r in results if r.get("ok")]
    res_text = _uniq([r["data"]["resolution"] for r in ok]) if ok else "?"
    lines = [
        f"# Smoke test at {res_text} px: Dinomaly2 on Modal (task #17)",
        "",
        f"<!-- Generated by `{REGENERATE_COMMAND}`; do not edit by hand. -->",
        "",
        "Labels: [P] statement of the Dinomaly2 repo or paper (with its source), [M] our "
        "measurement, [H] hypothesis or extrapolation, [A] assumption. Nothing here is a baseline: "
        "no checkpoint was saved, no metric was computed, and the holdout was not opened. Every "
        "number, table and data-dependent sentence below is produced by "
        f"`{REGENERATE_COMMAND}` from the result files in `{RESULTS_DIR_TEXT}/`.",
        "",
    ]
    lines += _section_result(results, recorded_config_sha256)
    lines += _section_parameters(results)
    lines += _section_measurements(results)
    lines += _section_spend(results)
    lines += _section_comparisons(results)
    lines += _section_decisions(results)
    lines += _section_projection(results, resolutions)
    lines += _section_differences(results)
    lines += _section_limitations(results)
    lines += _section_reproduce()
    lines += _section_plan_rows(results, resolutions)
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m project1.smoke_report <results_dir> <report.md>``.

    Writes the report and prints the draft plan rows (Vietnamese) to stdout.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: python -m project1.smoke_report <results_dir> <report.md>", file=sys.stderr)
        return 2
    from project1.config import load_config  # needs pydantic/PyYAML; kept out of module import

    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "configs" / "round0.yaml")
    sha_file = repo_root / "configs" / "round0.sha256"
    recorded = sha_file.read_text(encoding="utf-8").strip() if sha_file.is_file() else None
    results = st.load_results(Path(args[0]))
    if not results:
        print(f"no result files in {args[0]}", file=sys.stderr)
        return 1
    text = render_report(
        results, resolutions=list(cfg.resolutions), recorded_config_sha256=recorded
    )
    out = Path(args[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    rows = plan_rows(results, list(cfg.resolutions))
    if rows:
        sys.stdout.buffer.write(("\n".join(rows) + "\n").encode("utf-8"))  # UTF-8 on any console
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
