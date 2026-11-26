"""Tests for the gate, the launch rules and the report of task #77 (synthetic records, CPU only).

Prices are patched to round numbers (L40S 0.002 USD/s, no CPU or memory line), so the timeout is
500 s and the worst case $1.00. The synthetic resolutions (140, 280, 420) are test-only fixtures.
"""

import copy
import json
import math
from pathlib import Path

import pytest

from project1.analysis import smoke_1022_retry as retry
from project1.analysis import smoke_highres as hr
from project1.analysis import smoke_test as st
from project1.core.data import PATCH
from project1.ops import cost

RESOLUTIONS = [140, 280, 420]
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def round_prices(monkeypatch):
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "L40S", 0.002)
    monkeypatch.setattr(cost, "CPU_USD_PER_CORE_SECOND", 0.0)
    monkeypatch.setattr(cost, "MEM_USD_PER_GIB_SECOND", 0.0)


def rec(median=1.5, stamp="20261126T010000Z", **over):
    """A synthetic passing record (test-only fixture)."""
    out = {
        "run_id": f"smoke420-{stamp}-l40s-small",
        "gpu": "L40S",
        "params": {"resolution": 420, "seed": 9, "steps": 300},
        "data": {"resolution": 420},
        "ok": True,
        "problems": [],
        "seconds": 400.0,
        "gpu_hours": 400.0 / 3600,
        "gpu_total_mib": 45486.375,
        "cost_usd_in_container": 0.8,
        "cost_usd_upper": 0.9,
        "allocator_env": retry.ALLOCATOR,
        "allocator_backend": "native",
        "train": {
            "steps": 300,
            "steps_requested": 300,
            "losses": [0.5] * 300,
            "loss_all_finite": True,
            "step_seconds": {"median": median, "p90": median + 0.1},
            "peak_alloc_mib": 20480.0,
            "peak_reserved_mib": 30720.0,
        },
        "inference": {
            "outputs_all_finite": True,
            "map_shapes_ok": True,
            "seconds_per_image": {"median": 0.05},
            "peak_alloc_mib": 10240.0,
            "peak_reserved_mib": 12288.0,
        },
        "positions": {"encoder_token_count": (420 // PATCH) ** 2},
        "holdout_log_exists": False,
    }
    out.update(over)
    return out


def verdicts(record):
    return [c.ok for c in retry.gate(record)]


def test_timeout_and_worst_case_follow_the_cap():
    assert retry.job_timeout() == 500
    assert retry.worst_case_usd() == pytest.approx(1.0)


def test_target_resolution_is_the_largest_and_never_typed():
    assert retry.target_resolution([280, 140, 420]) == 420
    with pytest.raises(ValueError):
        retry.target_resolution([])


def test_passing_record_passes_every_condition():
    r = rec()
    assert verdicts(r) == [True, True, True, True]
    assert retry.passed(r)


@pytest.mark.parametrize(
    ("median", "expected"),
    [(1.97, True), (1.9799, True), (1.98, False), (1.9801, False), (2.5, False)],
)
def test_median_step_threshold_is_strict(median, expected):
    r = rec(median=median)
    assert verdicts(r)[3] is expected
    assert retry.passed(r) is expected


def test_median_exactly_1_98_fails_the_gate():
    assert retry.GATE_MEDIAN_STEP_SECONDS == 1.98
    assert not retry.passed(rec(median=1.98))


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, "1.0", True])
def test_missing_or_non_finite_median_fails(bad):
    r = rec()
    r["train"]["step_seconds"]["median"] = bad
    assert verdicts(r)[3] is False


def test_missing_train_block_fails_without_raising():
    r = rec()
    del r["train"]
    assert verdicts(r) == [False, False, True, False]


def test_oom_record_fails_every_condition():
    r = rec(ok=False, problems=["CUDA out of memory during training: boom"])
    r["train_oom"] = {"peak_alloc_mib": 25601.0, "peak_reserved_mib": 43454.0}
    del r["train"], r["inference"]
    assert verdicts(r) == [False, False, False, False]
    assert retry.peaks(r) == (25601.0, 43454.0)
    assert not retry.passed(r)


def test_fewer_than_300_steps_fails_the_outcome_and_the_loss_count():
    r = rec()
    r["train"]["steps"] = 299
    r["train"]["losses"] = [0.5] * 299
    assert verdicts(r)[0] is False
    assert verdicts(r)[1] is False


def test_nonfinite_loss_anywhere_fails_the_loss_condition():
    r = rec()
    r["train"]["losses"][17] = math.nan
    assert verdicts(r)[1] is False
    r2 = rec()
    r2["train"]["loss_all_finite"] = False
    assert verdicts(r2)[1] is False


def test_nonfinite_inference_fails_the_inference_condition():
    r = rec()
    r["inference"]["outputs_all_finite"] = False
    assert verdicts(r)[2] is False
    assert not retry.passed(r)


@pytest.mark.parametrize("value", [None, "", "expandable_segments:False", "max_split_size_mb:128"])
def test_allocator_not_applied_is_not_a_pass(value):
    r = rec(allocator_env=value)
    assert all(verdicts(r))
    assert not retry.allocator_applied(r)
    assert not retry.passed(r)


def test_launch_check_go_and_each_refusal():
    kw = {"resolution": 420, "seed": 9, "results": [], "resolutions": RESOLUTIONS}
    assert retry.launch_check(**kw) == []
    assert retry.launch_check(**{**kw, "seed": 1}) == ["wrong_seed"]
    assert retry.launch_check(**{**kw, "resolution": 280}) == ["wrong_resolution"]
    # any earlier result file (even a failed one) means the single launch is used
    assert retry.launch_check(**{**kw, "results": [rec(ok=False, cost_usd_upper=0.0)]}) == [
        "already_launched"
    ]
    # worst case $1.00 exactly at the cap is allowed, a lower cap refuses
    assert retry.launch_check(**kw, cap_usd=1.0) == []
    assert retry.launch_check(**kw, cap_usd=0.99) == ["over_cap"]


def test_launch_check_returns_ids_in_order():
    got = retry.launch_check(
        resolution=140, seed=1, results=[rec()], resolutions=RESOLUTIONS, cap_usd=0.5
    )
    assert got == ["wrong_seed", "wrong_resolution", "already_launched", "over_cap"]


def previous_oom():
    r = rec(
        stamp="20261125T134224Z",
        ok=False,
        problems=["CUDA out of memory during training: boom"],
    )
    r["train_oom"] = {"peak_alloc_mib": 25601.48, "peak_reserved_mib": 43454.0}
    del r["train"], r["inference"], r["allocator_env"], r["allocator_backend"]
    return r


def test_report_is_deterministic_and_states_each_condition():
    results, previous = [rec()], [previous_oom()]
    a = retry.render_report(results, previous, resolutions=RESOLUTIONS)
    b = retry.render_report(
        copy.deepcopy(results), copy.deepcopy(previous), resolutions=RESOLUTIONS
    )
    assert a == b
    assert a.endswith("\n")
    assert "\r" not in a
    assert "outcome ok over 300 steps" in a
    assert "training loss finite at every step" in a
    assert "inference outputs finite" in a
    assert "median step time < 1.98 s" in a
    assert "Gate verdict: **PASS**" in a
    assert "same allocator setting" in a
    assert "420 px" in a
    assert "20.00 / 30.00" in a  # peaks in GiB
    assert str(ROOT) not in a


def test_report_for_a_failure_names_the_next_steps():
    text = retry.render_report([rec(median=1.98)], [], resolutions=RESOLUTIONS)
    assert "Gate verdict: **FAIL**" in text
    assert "xFormers" in text
    assert "No #18 record" in text


def test_report_requires_a_record():
    with pytest.raises(ValueError):
        retry.render_report([], [], resolutions=RESOLUTIONS)


def test_ledger_row_text():
    text = "\n".join(retry.ledger_row_text([rec()]))
    assert "| #77 | $1.00 | $0.90" in text
    assert "$0.10 |" in text
    assert "2026-11-26" in text
    assert "PASS" in text


def test_main_writes_the_same_bytes_twice(tmp_path, capsys):
    results = tmp_path / "results"
    results.mkdir()
    (results / "a.json").write_text(json.dumps(rec()), encoding="utf-8")
    out1, out2 = tmp_path / "r1.md", tmp_path / "r2.md"
    assert retry.main([str(results), str(out1)]) == 0
    assert retry.main([str(results), str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    assert "Ledger row for #77" in capsys.readouterr().out


def test_job_uses_the_shared_parameters():
    assert retry.STEPS == hr.STEPS
    assert retry.SEED == hr.SEED
    assert retry.BACKBONE == hr.BACKBONE
