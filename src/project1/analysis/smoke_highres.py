"""Helpers for the smoke tests at the larger frozen resolutions (task #18). No torch at import.

The GPU job is ``modal_jobs/smoke_highres.py``; the report is ``project1.smoke_highres_report``.
This module holds what can be tested on a CPU: the fixed list of four jobs, the launch rules
(:func:`launch_check`), the classification of a result file (:func:`classify_outcome`), and the
check of the encoder's position handling (:func:`inspect_positions`, the only function that needs
torch, imported inside it).

Every value below is a row of the Parameters table of issue #18; the cost helpers are those of
``project1.smoke_test`` and are imported, not rewritten. The resolutions are never typed here: they
come from the frozen config (``resolutions``), read by the caller.
"""

from __future__ import annotations

from collections.abc import Sequence

from project1.analysis import smoke_test as st
from project1.analysis.smoke_report import tokens_per_image
from project1.core.data import PATCH

# --- Parameters of issue #18 (owner decisions of 2026-11-25) ------------------------------------
ISSUE_CAP_USD = 4.00  # decision (4); #55 ledger. NOT smoke_test.ISSUE_CAP_USD (#17's $3.00)
JOB_BUDGET_USD = 1.00  # decision (4): timeout = JOB_BUDGET_USD / price per second
# [A] Only has to exceed the budget-derived timeout of every GPU, so that #17's TIMEOUT_CEILING_S
# does not cut a job below its budget.
TIMEOUT_CEILING_S = 86400
GPUS = ("L4", "L40S")  # decision (2)
STEPS = 300  # decision (1); the default of `steps` in modal_jobs/smoke_392.py
SEED = 9  # decision (1); also the job argument --seed (recorded in params.seed)
BACKBONE = "dinov2reg_vit_small_14"  # decision (1); a key of dinomaly2_adapter.BACKBONE_SPECS
PER_GROUP = 2  # decision (1): dev images per (class, label)
NUM_WORKERS = 4  # the value of modal_jobs/smoke_392.py::NUM_WORKERS
MAX_ATTEMPTS = 2  # decision (4): one rerun, only after outcome `error`

OUTCOMES = ("ok", "oom", "timeout", "nonfinite", "wrong_output", "error")
REFUSALS = (
    "not_a_job",
    "earlier_job_missing",
    "already_done",
    "rerun_used",
    "over_cap",
    "wrong_seed",
)

Job = tuple[int, str]  # (resolution, gpu)


def jobs(resolutions: Sequence[int]) -> list[Job]:
    """The jobs of the issue, in the order they must run: ``(resolution, gpu)``.

    Every GPU of ``GPUS`` in order, and for each GPU every entry of the frozen ``resolutions``
    except the smallest (that one is #17's) in ascending order: the two larger resolutions on L4,
    then the same two on L40S. An empty or one-entry list gives no job.
    """
    larger = sorted({int(r) for r in resolutions})[1:]
    return [(res, gpu) for gpu in GPUS for res in larger]


def job_timeout(gpu: str) -> int:
    """Modal timeout in seconds: ``floor(JOB_BUDGET_USD / price_per_second(gpu))``, no other cap.

    ``smoke_test.timeout_for`` with this issue's ceiling, so that a job that hits the timeout
    costs at most ``JOB_BUDGET_USD``.
    """
    return st.timeout_for(gpu, JOB_BUDGET_USD, ceiling_s=TIMEOUT_CEILING_S)


def worst_case_usd(gpu: str) -> float:
    """Cost of a job of ``gpu`` that runs until its timeout (GPU + reserved CPU + memory)."""
    return st.cost_usd(job_timeout(gpu), gpu)


# =================================================================================================
# outcome of a result file
# =================================================================================================


def _problems(record: dict) -> list[str]:
    return [str(p) for p in (record.get("problems") or [])]


def resolution_of(record: dict) -> int | None:
    value = (record.get("params") or {}).get("resolution")
    if value is None:
        value = (record.get("data") or {}).get("resolution")
    return None if value is None else int(value)


def classify_outcome(record: dict) -> str:
    """The outcome of one result record: one of ``OUTCOMES``; the first match wins.

    1. ``timeout``: the remote call raised (``seconds`` is ``None``) and the recorded error text
       starts with ``FunctionTimeoutError``.
    2. ``oom``: a ``train_oom`` field exists, or a problem starts with ``CUDA out of memory``, or an
       exception problem starts with ``OutOfMemoryError``.
    3. ``nonfinite``: ``train.loss_all_finite`` or ``inference.outputs_all_finite`` is false.
    4. ``wrong_output``: ``inference.map_shapes_ok`` is false, or the recorded
       ``positions.encoder_token_count`` differs from ``tokens_per_image(resolution, PATCH)``.
    5. ``error``: ``ok`` is false for any other reason, or ``holdout_log_exists`` is true.
    6. ``ok`` otherwise.

    Absent fields never match a rule (a run that stopped early has no ``inference`` block).
    """
    problems = _problems(record)
    if record.get("seconds") is None and any(
        p.startswith("FunctionTimeoutError") for p in problems
    ):
        return "timeout"
    if (
        "train_oom" in record
        or any(p.startswith("CUDA out of memory") for p in problems)
        or any(p.startswith("OutOfMemoryError") for p in problems)
    ):
        return "oom"
    train = record.get("train") or {}
    inference = record.get("inference") or {}
    if train.get("loss_all_finite") is False or inference.get("outputs_all_finite") is False:
        return "nonfinite"
    positions = record.get("positions")
    resolution = resolution_of(record)
    token_mismatch = (
        isinstance(positions, dict)
        and resolution is not None
        and positions.get("encoder_token_count") != tokens_per_image(resolution, PATCH)
    )
    if inference.get("map_shapes_ok") is False or token_mismatch:
        return "wrong_output"
    if not record.get("ok") or record.get("holdout_log_exists") is True:
        return "error"
    return "ok"


# =================================================================================================
# launch rules
# =================================================================================================


def job_of(record: dict) -> Job | None:
    """``(resolution, gpu)`` of a result record, or ``None`` when it does not say."""
    resolution = resolution_of(record)
    gpu = record.get("gpu")
    return None if resolution is None or gpu is None else (resolution, str(gpu))


def attempts_of(results: Sequence[dict], resolution: int, gpu: str) -> list[dict]:
    """The result records of one job, oldest first (by run id)."""
    mine = [r for r in results if job_of(r) == (resolution, gpu)]
    return sorted(mine, key=lambda r: str(r.get("run_id")))


def spent_usd(results: Sequence[dict]) -> float:
    """Sum of ``cost_usd_upper`` over all records (failed and rerun runs included; a missing
    value counts as 0), the same rule as ``smoke_test.spent_so_far``."""
    return sum(float(r.get("cost_usd_upper") or 0.0) for r in results)


def launch_check(
    *,
    resolution: int,
    gpu: str,
    seed: int,
    results: Sequence[dict],
    resolutions: Sequence[int],
    cap_usd: float = ISSUE_CAP_USD,
) -> list[str]:
    """The refusal ids of ``REFUSALS`` that apply to starting ``(resolution, gpu)``; ``[]`` = go.

    ``results`` are all result records already written for this issue; ``resolutions`` is the
    frozen config's list. Rules:

    - ``wrong_seed``: ``seed`` is not ``SEED``.
    - ``not_a_job``: ``(resolution, gpu)`` is not in ``jobs(resolutions)``.
    - ``earlier_job_missing``: a job before it in ``jobs(resolutions)`` has no result file.
    - ``already_done``: the job has an attempt whose outcome is not ``error`` (so ``ok``, ``oom``,
      ``timeout``, ``nonfinite`` and ``wrong_output`` allow no rerun).
    - ``rerun_used``: every attempt of the job ended in ``error`` and there are already
      ``MAX_ATTEMPTS`` of them (one rerun after an ``error``, never a third attempt).
    - ``over_cap``: spent so far (``cost_usd_upper`` of every record) plus the job's worst case
      (:func:`worst_case_usd`) exceeds ``cap_usd``; exactly at the cap is allowed
      (``smoke_test.can_launch``).

    The cap and the job rules are evaluated only for a known job. The ids come back in the order
    of ``REFUSALS``.
    """
    found: set[str] = set()
    if seed != SEED:
        found.add("wrong_seed")
    plan = jobs(resolutions)
    key = (int(resolution), gpu)
    if key not in plan:
        found.add("not_a_job")
    else:
        if any(not attempts_of(results, *earlier) for earlier in plan[: plan.index(key)]):
            found.add("earlier_job_missing")
        previous = attempts_of(results, *key)
        if any(classify_outcome(r) != "error" for r in previous):
            found.add("already_done")
        elif len(previous) >= MAX_ATTEMPTS:
            found.add("rerun_used")
        if not st.can_launch(spent_usd(results), worst_case_usd(gpu), cap_usd=cap_usd):
            found.add("over_cap")
    return [r for r in REFUSALS if r in found]


# =================================================================================================
# position handling of the encoder
# =================================================================================================


def describe_encoder(encoder: object, *, encoder_token_count: int, prefix_token_count: int) -> dict:
    """The ``positions`` record from an encoder module and the two token counts (plain types).

    ``rope_module_names`` are the names of the encoder's submodules (``named_modules()``) that
    contain ``rope``, case-insensitive. Missing attributes are recorded as ``None``.
    """
    pos_embed = getattr(encoder, "pos_embed", None)
    interpolate = getattr(encoder, "interpolate_pos_encoding", None)
    offset = getattr(encoder, "interpolate_offset", None)
    antialias = getattr(encoder, "interpolate_antialias", None)
    return {
        "pos_embed_shape": None if pos_embed is None else [int(d) for d in pos_embed.shape],
        "has_interpolate_pos_encoding": callable(interpolate),
        "rope_module_names": sorted(
            name for name, _ in encoder.named_modules() if "rope" in name.lower()
        ),
        "interpolate_offset": None if offset is None else float(offset),
        "interpolate_antialias": None if antialias is None else bool(antialias),
        "encoder_token_count": int(encoder_token_count),
        "prefix_token_count": int(prefix_token_count),
    }


def inspect_positions(model: object, resolution: int, device: str) -> dict:
    """Run once after ``build_model``, before training: what the encoder does with ``resolution``.

    One all-zero image of ``resolution`` goes through the encoder exactly as ``Dinomaly.forward``
    does it (``prepare_tokens``, then the blocks up to the last target layer), under
    ``torch.no_grad()`` with the model in eval mode; the patch tokens at the output (class and
    register tokens removed) are counted. Reads the encoder only; changes no upstream or adapter
    code. Needs torch (imported here); the model's train/eval mode is restored.
    """
    import torch

    encoder = model.encoder
    prefix = 1 + int(getattr(encoder, "num_register_tokens", 0))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            x = encoder.prepare_tokens(torch.zeros(1, 3, resolution, resolution, device=device))
            last = model.target_layers[-1]
            for i, block in enumerate(encoder.blocks):
                if i > last:
                    break
                x = block(x)
            count = int(x.shape[1]) - prefix
    finally:
        model.train(was_training)
    return describe_encoder(encoder, encoder_token_count=count, prefix_token_count=prefix)


def positions_problem(positions: dict, resolution: int) -> str | None:
    """A problem text when the encoder's token count differs from ``(resolution / PATCH) ** 2``."""
    expected = tokens_per_image(resolution, PATCH)
    if positions.get("encoder_token_count") == expected:
        return None
    return (
        f"encoder produced {positions.get('encoder_token_count')} patch tokens at {resolution} px, "
        f"expected {expected} ({resolution} / {PATCH} per side)"
    )
