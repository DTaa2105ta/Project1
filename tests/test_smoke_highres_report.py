"""Tests for the generated report and the estimate of task #18.

Expected values are hand-computed from synthetic records (test-only fixtures). Prices are patched
to round numbers (L4 0.001 USD/s, L40S 0.002 USD/s, no CPU or memory line), so a job's timeout is
1000 s (L4) or 500 s (L40S), a worst case is $1.00, and a step of s seconds costs s / 1000 USD on
L4 and s / 500 USD on L40S. Synthetic resolutions 140, 280, 420 have 100, 400, 900 patch tokens.
"""

import re
from pathlib import Path

import pytest

from project1.analysis import smoke_highres as hr
from project1.analysis import smoke_highres_report as shr
from project1.analysis import smoke_report as sr
from project1.analysis import smoke_test as st
from project1.core.config import load_config
from project1.core.data import PATCH
from project1.model.dinomaly2_adapter import DEVIATIONS
from project1.ops import cost

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "reports" / "smoke_highres" / "results"
REPORT = ROOT / "reports" / "smoke_highres" / "report.md"
RESOLUTIONS = [140, 280, 420]
J1, J2, J3, J4 = (280, "L4"), (420, "L4"), (280, "L40S"), (420, "L40S")
BACKBONE = hr.BACKBONE


@pytest.fixture(autouse=True)
def round_prices(monkeypatch):
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "L4", 0.001)
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "L40S", 0.002)
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "T4", 0.0005)
    monkeypatch.setattr(cost, "CPU_USD_PER_CORE_SECOND", 0.0)
    monkeypatch.setattr(cost, "MEM_USD_PER_GIB_SECOND", 0.0)


def rec(
    job=J1,
    kind="ok",
    stamp="20260101T000000Z",
    step=1.0,
    attempt=1,
    wall=100.0,
    seconds=80.0,
    alloc_mib=4096.0,
    total_mib=20480.0,
    problem=None,
):
    """A synthetic result record (test-only fixture) of kind ok, oom, error or timeout."""
    res, gpu = job
    tokens = (res // PATCH) ** 2
    price = st.price_per_second(gpu)
    out = {
        "run_id": f"smoke{res}-{stamp}-{gpu.lower()}-small",
        "gpu": gpu,
        "backbone": BACKBONE,
        "params": {
            "resolution": res,
            "seed": 9,
            "steps": 300,
            "per_group": 2,
            "attempt": attempt,
        },
        "data": {"resolution": res, "train_images": 8},
        "split_file_sha256": "f" * 64,
        "config_sha256": "c" * 64,
        "submodule_commit": "d" * 40,
        "gpu_total_mib": total_mib,
        "ok": True,
        "problems": [],
        "train": {
            "steps": 300,
            "batch_size": 16,
            "loss_all_finite": True,
            "nonfinite_step": None,
            "step_seconds": {"median": step},
            "peak_alloc_mib": alloc_mib,
            "peak_reserved_mib": alloc_mib * 1.5,
        },
        "inference": {
            "outputs_all_finite": True,
            "map_shapes_ok": True,
            "expected_map_shape": [1, 1, res, res],
            "seconds_per_image": {"median": 0.02},
        },
        "positions": {
            "pos_embed_shape": [1, 1370, 384],
            "has_interpolate_pos_encoding": True,
            "rope_module_names": [],
            "interpolate_offset": 0.1,
            "interpolate_antialias": False,
            "encoder_token_count": tokens,
            "prefix_token_count": 5,
        },
        "holdout_log_exists": False,
        "seconds": seconds,
        "gpu_hours": seconds / 3600,
        "cost_usd_in_container": seconds * price,
        "wall_seconds": wall,
        "cost_usd_upper": wall * price,
        "timeout_seconds": hr.job_timeout(gpu),
    }
    if kind == "oom":
        out["ok"] = False
        out["problems"] = [problem or "CUDA out of memory during training: Tried to allocate 1 GiB"]
        out["train_oom"] = {
            "peak_alloc_mib": 20000.0,
            "peak_reserved_mib": 21000.0,
            "gpu_total_mib": total_mib,
        }
        del out["train"], out["inference"], out["holdout_log_exists"]
    elif kind == "error":
        out["ok"] = False
        out["problems"] = [problem or "RuntimeError: a bug of ours"]
        for key in ("train", "inference", "positions", "holdout_log_exists"):
            del out[key]
    elif kind == "timeout":
        out.update(
            ok=False,
            problems=["FunctionTimeoutError: the job timed out"],
            seconds=None,
            gpu_hours=None,
            cost_usd_in_container=None,
        )
        for key in ("train", "inference", "positions", "holdout_log_exists", "gpu_total_mib"):
            del out[key]
    return out


def baseline_rec(**kw):
    """The #17 run of the 392 row at the smallest synthetic resolution (140 px, 100 tokens)."""
    kw.setdefault("step", 0.2)
    kw.setdefault("stamp", "20250101T000000Z")
    r = rec((140, "L4"), **kw)
    del r["positions"], r["params"]["attempt"]  # #17 records have neither
    return r


# Scenario A: every job of the issue; (420, L4) runs out of memory, (420, L40S) is a bug of ours.
def scenario_a():
    return [
        rec(J1, step=1.0, stamp="20260101T000100Z"),
        rec(J2, "oom", stamp="20260101T000200Z", wall=50.0),
        rec(J3, step=0.4, stamp="20260101T000300Z", wall=60.0),
        rec(J4, "error", stamp="20260101T000400Z", wall=10.0, seconds=5.0),
    ]


# Scenario B: all four runs are ok. Steps: 280 px 1.0 (L4) and 0.4 (L40S); 420 px 3.0 and 1.0.
def scenario_b():
    return [
        rec(J1, step=1.0, stamp="20260101T000100Z"),
        rec(J2, step=3.0, stamp="20260101T000200Z"),
        rec(J3, step=0.4, stamp="20260101T000300Z"),
        rec(J4, step=1.0, stamp="20260101T000400Z"),
    ]


def render(results, baseline=None):
    return shr.render_report(
        results, [baseline_rec()] if baseline is None else baseline, resolutions=RESOLUTIONS
    )


def section(text, title):
    """The text of one ``## <title>`` section."""
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert m, f"no section {title!r}"
    return m.group(1)


# --- the estimate -------------------------------------------------------------------------------


def test_estimate_starts_with_the_label_line_and_has_hand_computed_numbers():
    text = shr.render_estimate([baseline_rec()], RESOLUTIONS)
    assert text.splitlines()[0] == "[H] cost estimate before any job"
    assert text.endswith("\n") and "\r" not in text
    # L4 projection: base 0.2 s at 100 tokens; 400 tokens 0.8 s/step, 300 steps 240 s, 0.001 USD/s
    assert (
        "| 1 | 280 | L4 | 400 | 1000 | $1.000 | [H] 0.800 s/step, 240 s for 300 steps, $0.240 |"
        in text
    )
    # 900 tokens: 1.8 s/step, 540 s, $0.540
    assert (
        "| 2 | 420 | L4 | 900 | 1000 | $1.000 | [H] 1.800 s/step, 540 s for 300 steps, $0.540 |"
        in text
    )
    # L40S timeout 500 s and no measurement
    assert (
        "| 3 | 280 | L40S | 400 | 500 | $1.000 | no point estimate: no L40S measurement exists |"
        in text
    )
    assert (
        "| 4 | 420 | L40S | 900 | 500 | $1.000 | no point estimate: no L40S measurement exists |"
        in text
    )
    assert (
        "Sum of the 4 worst cases (every job runs to its timeout): $4.000 against the cap of $4.00"
        in text
    )
    assert "within the cap (margin $0.000)" in text
    assert "`smoke392" not in text  # the 392 baseline run id of the real files is not used here
    assert baseline_rec()["run_id"] in text


def test_estimate_sum_flips_against_the_cap(monkeypatch):
    monkeypatch.setattr(hr, "ISSUE_CAP_USD", 3.5)
    text = shr.render_estimate([baseline_rec()], RESOLUTIONS)
    assert "**EXCEEDS the cap** (by $0.500)" in text


def test_estimate_without_a_baseline_run_has_no_point_estimate_at_all():
    text = shr.render_estimate([], RESOLUTIONS)
    assert text.count("no point estimate: no L4 measurement exists") == 2
    assert text.count("no point estimate: no L40S measurement exists") == 2
    assert "No projection" in text


def test_estimate_uses_an_l40s_baseline_when_one_exists():
    l40s = rec((140, "L40S"), step=0.1, stamp="20250101T000001Z")
    text = shr.render_estimate([baseline_rec(), l40s], RESOLUTIONS)
    # 400 tokens: 0.4 s/step, 120 s, price 0.002
    assert "[H] 0.400 s/step, 120 s for 300 steps, $0.240" in text
    assert "no point estimate" not in text


def test_estimate_picks_the_latest_ok_l4_run_and_ignores_failed_ones():
    old = baseline_rec(step=9.0, stamp="20240101T000000Z")
    new = baseline_rec(step=0.2)
    failed = baseline_rec(step=7.0, stamp="20250202T000000Z")
    failed["ok"] = False
    text = shr.render_estimate([old, new, failed], RESOLUTIONS)
    assert "0.800 s/step" in text and new["run_id"] in text


# --- the table ----------------------------------------------------------------------------------


def test_table_rows_hand_computed():
    text = render(scenario_a())
    table = section(text, "Table")
    # 392-style baseline row (140 px here): VRAM 4096 -> 4.00 GiB, reserved 6144 -> 6.00 GiB;
    # in-container 80 s x 0.001 = $0.080, wall 100 s x 0.001 = $0.100
    assert (
        "| 140 | 100 | L4 | n/a | ok | 4.00 / 6.00 | 0.200 | 0.0200 | $0.080 / $0.100 | "
        f"{baseline_rec()['run_id']} (#17) |"
    ) in table
    assert (
        "| 280 | 400 | L4 | 1 | ok | 4.00 / 6.00 | 1.000 | 0.0200 | $0.080 / $0.100 | "
        "smoke280-20260101T000100Z-l4-small |"
    ) in table
    # oom: the VRAM cells are the values at failure (20000 MiB = 19.53 GiB, 21000 MiB = 20.51 GiB)
    assert (
        "| 420 | 900 | L4 | 1 | oom | 19.53 / 20.51 at failure | n/a | n/a | $0.080 / $0.050 | "
        "smoke420-20260101T000200Z-l4-small |"
    ) in table
    # L40S ok: 80 s x 0.002 = $0.160 in-container, 60 s x 0.002 = $0.120 wall
    assert "| 280 | 400 | L40S | 1 | ok | 4.00 / 6.00 | 0.400 | 0.0200 | $0.160 / $0.120 |" in table
    # error before anything was measured: every measurement cell is n/a (5 s x 0.002, 10 s x 0.002)
    assert "| 420 | 900 | L40S | 1 | error | n/a | n/a | n/a | $0.010 / $0.020 |" in table


def test_table_timeout_row_has_no_in_container_cost():
    table = section(render([rec(J1, "timeout", wall=1000.0)]), "Table")
    assert "| 280 | 400 | L4 | 1 | timeout | n/a | n/a | n/a | n/a / $1.000 |" in table


def test_table_without_a_baseline_says_so():
    text = shr.render_report(scenario_a(), [], resolutions=RESOLUTIONS)
    assert "No 392 row" in section(text, "Table") and "(#17)" not in section(text, "Table")


def test_total_spend_and_ledger_row_hand_computed():
    table = section(render(scenario_a()), "Table")
    # upper bounds: 100 s x 0.001 = 0.1; 50 s x 0.001 = 0.05; 60 s x 0.002 = 0.12;
    # 10 s x 0.002 = 0.02
    # = 0.29; in-container: 0.08 + 0.08 + 0.16 + 0.01 = 0.33
    assert "**Total spend** (4 run(s)" in table
    assert "$0.2900 upper bound (wall-clock), $0.3300 in-container" in table
    assert (
        "The upper bound is 7.2% of the $4.00 cap of this issue; "
        "remainder $3.7100 (within the cap)." in table
    )
    assert (
        "| #18 | $4 | $0.29 (upper bound, wall-clock; $0.33 in-container) | $3.71 | 2026-01-01 | "
        "smoke280-20260101T000100Z-l4-small, smoke420-20260101T000200Z-l4-small, "
        "smoke280-20260101T000300Z-l40s-small, smoke420-20260101T000400Z-l40s-small |"
    ) in table
    assert (
        "Ledger row for #18" in table
        and "| Issue | Cap | Spent | Remaining | Date | Run-id |" in table
    )


def test_total_spend_counts_reruns_and_flags_the_cap(monkeypatch):
    monkeypatch.setattr(hr, "ISSUE_CAP_USD", 0.1)
    runs = scenario_a() + [rec(J4, "error", stamp="20260101T000500Z", wall=10.0, attempt=2)]
    table = section(render(runs), "Table")
    assert "(5 run(s)" in table and "**OVER THE CAP**" in table
    assert "- (420 px, L40S): 2 attempt(s): error, error" in table


def test_jobs_overview_lists_missing_jobs_and_too_many_files():
    table = section(render([rec(J1)]), "Table")
    assert "- (280 px, L4): 1 attempt(s): ok" in table
    assert "- (420 px, L40S): 0 attempt(s): no result file" in table
    assert (
        "Every job has a result file: **NO**, missing (420, 'L4'), (280, 'L40S'), (420, 'L40S')."
        in table
    )
    full = section(render(scenario_b()), "Table")
    assert "Every job has a result file: yes. No job has more than 2 files: yes." in full
    three = [rec(J1, "error", stamp=f"2026010100000{i}Z") for i in range(3)]
    assert "No job has more than 2 files: **NO**" in section(render(three), "Table")


def test_ledger_date_comes_from_the_run_ids_not_the_clock():
    assert (
        shr.ledger_date([rec(stamp="20261125T102512Z"), rec(J2, stamp="20261126T000000Z")])
        == "2026-11-26"
    )
    assert shr.ledger_date([{"run_id": "no-stamp"}]) == shr.DRAFT_DATE_CELL


# --- checks -------------------------------------------------------------------------------------


def block(text, run_id):
    m = re.search(rf"^### `{re.escape(run_id)}`.*?(?=^### |^## |\Z)", text, re.S | re.M)
    assert m, run_id
    return m.group(0)


def test_checks_for_an_ok_run_all_lines_pass():
    b = block(section(render(scenario_a()), "Checks"), "smoke280-20260101T000100Z-l4-small")
    assert "(280 px, L4, attempt 1, outcome ok)" in b
    assert "- (a) configuration against #17: identical" in b
    assert "- (b) timeout: pass (recorded 1000 s; floor($1.00 / price) = 1000 s)" in b
    assert "- (c) positional encoding mechanism: interpolation;" in b
    assert '"encoder_token_count": 400' in b and '"rope_module_names": []' in b
    assert (
        "- (d) token grid: adapts (encoder_token_count 400; "
        "expected (280 / 14)^2 = 400, a 20 x 20 grid)" in b
    )
    assert (
        "- (e) finiteness: training loss finite at every step: yes; inference outputs finite: yes"
        in b
    )
    assert "- (f) anomaly map shape: pass (recorded expected_map_shape [1, 1, 280, 280])" in b
    assert "holdout opens: 0" in b and "no checkpoint saved, no metric computed" in b


def test_checks_for_an_oom_run_say_not_reached_where_data_is_missing():
    b = block(section(render(scenario_a()), "Checks"), "smoke420-20260101T000200Z-l4-small")
    assert "outcome oom" in b
    assert "(c) positional encoding mechanism: interpolation;" in b  # recorded before training
    assert "adapts (encoder_token_count 900" in b
    assert "training loss finite at every step: not reached: oom" in b
    assert "inference outputs finite: not reached: oom" in b
    assert "- (f) anomaly map shape: not reached: oom" in b
    assert "holdout opens: not reached: oom" in b
    assert "identical on the recorded fields; not reached: oom for batch size" in b
    assert "recorded problems: CUDA out of memory during training" in b


def test_checks_for_an_error_and_a_timeout_run_have_no_position_evidence():
    text = section(render([*scenario_a(), rec(J1, "timeout", stamp="20260101T000050Z")]), "Checks")
    b = block(text, "smoke420-20260101T000400Z-l40s-small")
    assert "outcome error" in b
    assert "(c) positional encoding mechanism: not reached: error" in b
    assert "(d) token grid: not reached: error" in b
    t = block(text, "smoke280-20260101T000050Z-l4-small")
    assert "outcome timeout" in t and "(c) positional encoding mechanism: not reached: timeout" in t
    assert "recorded problems: FunctionTimeoutError" in t


def test_check_a_lists_the_differing_fields():
    other = rec(J1)
    other["params"]["steps"] = 5
    other["config_sha256"] = "0" * 64
    other["train"]["batch_size"] = 2
    b = block(section(render([other]), "Checks"), other["run_id"])
    assert (
        "differs: steps: 5 vs 300; batch size: 2 vs 16; "
        "config_sha256: 000000000000... vs cccccccccccc..." in b
    )
    ok = block(section(render([rec(J1)]), "Checks"), rec(J1)["run_id"])
    assert "(a) configuration against #17: identical" in ok


def test_check_a_without_a_baseline():
    text = shr.render_report([rec(J1)], [], resolutions=RESOLUTIONS)
    assert "no #17 run selected: nothing to compare with" in section(text, "Checks")


def test_check_b_timeout_flips():
    r = rec(J1)
    r["timeout_seconds"] = 999
    b = block(section(render([r]), "Checks"), r["run_id"])
    assert "- (b) timeout: FAIL (recorded 999 s; floor($1.00 / price) = 1000 s)" in b


def test_check_c_mechanism_flips_with_the_recorded_fields():
    rope = rec(J1)
    rope["positions"]["rope_module_names"] = ["blocks.0.rope"]
    rope_nointerp = rec(J2, stamp="B")
    rope_nointerp["positions"].update(has_interpolate_pos_encoding=False, rope_module_names=["r"])
    neither = rec(J3, stamp="C")
    neither["positions"]["has_interpolate_pos_encoding"] = False
    both_flags = rec(J4, stamp="D")
    both_flags["positions"]["has_interpolate_pos_encoding"] = True
    text = section(render([rope, rope_nointerp, neither, both_flags]), "Checks")
    assert "(c) positional encoding mechanism: rope;" in block(text, rope["run_id"])
    assert "(c) positional encoding mechanism: rope;" in block(text, rope_nointerp["run_id"])
    assert "(c) positional encoding mechanism: unknown;" in block(text, neither["run_id"])
    assert "(c) positional encoding mechanism: interpolation;" in block(text, both_flags["run_id"])


def test_check_d_grid_flips_with_the_token_count():
    r = rec(J1)
    r["positions"]["encoder_token_count"] = 399
    b = block(section(render([r]), "Checks"), r["run_id"])
    assert "outcome wrong_output" in b
    assert (
        "(d) token grid: does not adapt (encoder_token_count 399; expected (280 / 14)^2 = 400" in b
    )


def test_check_e_f_g_flip_with_the_data():
    r = rec(J1)
    r["train"].update(loss_all_finite=False, nonfinite_step=7)
    r["inference"].update(outputs_all_finite=False, map_shapes_ok=False)
    r["holdout_log_exists"] = True
    b = block(section(render([r]), "Checks"), r["run_id"])
    assert "training loss finite at every step: **NO** (first non-finite step 7)" in b
    assert "inference outputs finite: **NO**" in b
    assert "(f) anomaly map shape: FAIL" in b
    assert "holdout opens: **a holdout access log existed after the run**" in b


# --- GPU and cost -------------------------------------------------------------------------------


def test_gpu_cost_a_larger_gpu_needed_iff_l4_not_ok_and_l40s_ok():
    a = section(render(scenario_a()), "GPU and cost")
    assert "| 280 | ok | ok | not needed |" in a
    assert "| 420 | oom | error | not needed |" in a  # neither fits: not needed (nothing to buy)
    both = [rec(J1), rec(J2, "oom", stamp="B"), rec(J3, stamp="C"), rec(J4, stamp="D")]
    assert "| 420 | oom | ok | larger GPU needed |" in section(render(both), "GPU and cost")
    only_small = [rec(J1, "oom"), rec(J2, "oom", stamp="B"), rec(J3, stamp="C")]
    t = section(render(only_small), "GPU and cost")
    assert (
        "| 280 | oom | ok | larger GPU needed |" in t
        and "| 420 | oom | no result | not needed |" in t
    )


def test_gpu_cost_b_difference_and_no_comparison():
    a = section(render(scenario_a()), "GPU and cost")
    # 280 px: L4 1.0 s = 0.001 USD; L40S 0.4 s = 0.4 * 0.002 = 0.0008 USD;
    # differences -0.6 s, -0.0002 USD
    assert (
        "- 280 px: L4 1.000 s and $0.001000 per step; L40S 0.400 s and $0.000800 per step; "
        "difference (L40S minus L4) -0.600 s and -0.000200 USD per step."
    ) in a
    assert "- 420 px: no measurement: oom on L4, error on L40S." in a
    one = [rec(J1), rec(J2, "oom", stamp="B"), rec(J3, stamp="C"), rec(J4, stamp="D")]
    t = section(render(one), "GPU and cost")
    assert "- 420 px: L40S 1.000 s and $0.002000 per step; no comparison: oom on L4." in t
    l4_only = [rec(J1), rec(J2, stamp="B")]
    assert "no comparison: no result on L40S." in section(render(l4_only), "GPU and cost")


def test_gpu_cost_c_cheapest_gpu_and_cap_verdicts_hand_computed():
    t = section(render(scenario_b()), "GPU and cost")
    # 392-row stand-in (140 px): 0.2 s x 0.001 x 10000 = $2.00 (#20 cap $3.00: within)
    assert "| 140 (#17) | L4 | 0.200 | $2.00 |" in t
    # 280 px: L4 0.001/step, L40S 0.4 x 0.002 = 0.0008/step: cheapest L40S, 0.0008 x 10000 = $8.00
    assert "| 280 | L40S | 0.400 | $8.00 |" in t
    # 420 px: L4 3.0 x 0.001 = 0.003/step; L40S 1.0 x 0.002 = 0.002/step: cheapest L40S, $20.00
    assert "| 420 | L40S | 1.000 | $20.00 |" in t
    assert "- #20 (140 px): $2.00 within the $3.00 cap." in t
    assert "- #23 (280 + 420 px together): $28.00 **EXCEEDS** the $15.00 cap." in t
    assert "stop and review before any dev score (plan section 14, 2026-11-25)" in t


def test_gpu_cost_c_sentence_flips_with_the_caps(monkeypatch):
    monkeypatch.setattr(shr, "CAP_OTHERS_USD", 28.0)  # exactly the total: within
    t = section(render(scenario_b()), "GPU and cost")
    assert "$28.00 within the $28.00 cap." in t and "stop and review" not in t
    monkeypatch.setattr(shr, "CAP_SMALLEST_USD", 1.5)  # $2.00 now exceeds #20's cap
    t2 = section(render(scenario_b()), "GPU and cost")
    assert "- #20 (140 px): $2.00 **EXCEEDS** the $1.50 cap." in t2 and "stop and review" in t2


def test_gpu_cost_c_cheapest_can_be_l4_and_uses_only_ok_runs():
    cheap_l4 = [rec(J1, step=0.1), rec(J3, step=0.1, stamp="B")]  # L4 0.0001, L40S 0.0002 USD/step
    t = section(render(cheap_l4), "GPU and cost")
    assert "| 280 | L4 | 0.100 | $1.00 |" in t
    assert "| 420 | n/a | n/a | no projection: no `ok` run |" in t
    assert "- #23 (280 + 420 px together): not computable (a resolution has no `ok` run)." in t
    only_l40s = [rec(J1, "oom"), rec(J3, step=0.5, stamp="B")]  # L4 oom: only L40S counts
    assert "| 280 | L40S | 0.500 | $10.00 |" in section(render(only_l40s), "GPU and cost")


def test_gpu_cost_d_measured_over_linear_projection():
    t = section(render(scenario_b()), "GPU and cost")
    # linear from 100 tokens at 0.2 s: 400 tokens 0.8 s, 900 tokens 1.8 s; measured 1.0 and 3.0
    assert (
        "- 280 px: measured 1.000 s per step; projection 0.800 s; measured / projected = 1.25." in t
    )
    assert (
        "- 420 px: measured 3.000 s per step; projection 1.800 s; measured / projected = 1.67." in t
    )
    a = section(render(scenario_a()), "GPU and cost")
    assert "- 420 px" not in a.split("(d)")[1]  # the oom run has no measured step time


def test_gpu_cost_without_a_baseline_does_not_invent_a_projection():
    text = shr.render_report(scenario_b(), [], resolutions=RESOLUTIONS)
    t = section(text, "GPU and cost")
    assert "| 140 | n/a | n/a | no projection: no #17 run |" in t
    assert "- #20 (140 px): not computable (no projection)." in t
    assert "no #17 run to project from." in t


# --- plan 14 draft ------------------------------------------------------------------------------


def test_plan14_draft_for_a_failed_last_job():
    t = section(render(scenario_a()), "Plan 14 draft")
    row = next(line for line in t.splitlines() if line.startswith("| YYYY-MM-DD |"))
    assert row.count("|") == 4  # `| date | change | reason |`
    assert "Độ phân giải 420px không chạy được trên L40S" in row
    assert "kết quả `error`" in row and "smoke420-20260101T000400Z-l40s-small" in row
    assert "vấn đề ghi nhận đầu tiên: RuntimeError: a bug of ours" in row
    assert "đỉnh VRAM lúc lỗi: không ghi nhận" in row  # the run died before any VRAM was measured
    assert "[H] Đề xuất mức thay thế: dùng 280px (đã đo `ok` trên L4, L40S trong #18)" in row
    assert "cần smoke test riêng trước khi dùng" in row
    assert t.rstrip().endswith("[H] Owner decision:")


def test_plan14_draft_states_the_vram_at_failure_in_vietnamese_decimals():
    runs = [
        rec(J1),
        rec(J2, "oom", stamp="B"),
        rec(J3, stamp="C"),
        rec(J4, "oom", stamp="D", total_mib=47104.0),
    ]
    row = shr.plan_draft_row(runs, RESOLUTIONS)
    # 20000 MiB = 19.53125 GiB -> 19,53; 47104 MiB = 46 GiB
    assert "kết quả `oom`" in row and "đỉnh VRAM lúc lỗi 19,53 GiB so với 46,00 GiB của GPU" in row


def test_plan14_draft_without_any_measured_substitute():
    runs = [
        rec(J1, "oom"),
        rec(J2, "oom", stamp="B"),
        rec(J3, "oom", stamp="C"),
        rec(J4, "oom", stamp="D"),
    ]
    row = shr.plan_draft_row(runs, RESOLUTIONS)
    assert "[H] Đề xuất mức thay thế: không có mức thay thế đã đo." in row


def test_plan14_draft_proposes_the_largest_ok_resolution():
    runs = [rec(J1), rec(J2, stamp="B"), rec(J3, stamp="C"), rec(J4, "oom", stamp="D")]
    row = shr.plan_draft_row(runs, RESOLUTIONS)
    assert "dùng 420px (đã đo `ok` trên L4 trong #18)" in row  # 420 ok on L4 only


def test_plan14_no_draft_when_the_last_job_is_ok_and_not_generated_when_missing():
    ok = section(render(scenario_b()), "Plan 14 draft")
    assert "no draft entry: 420 ran on L40S" in ok and "YYYY-MM-DD" not in ok
    assert "[H] Owner decision:" not in ok
    missing = section(render([rec(J1)]), "Plan 14 draft")
    assert "not generated: no result file for (420 px, L40S)." in missing


def test_plan14_draft_cell_is_one_line_without_pipes():
    r = rec(J4, "error", problem="RuntimeError: a | b\nsecond line   with   spaces")
    row = shr.plan_draft_row([r], RESOLUTIONS)
    assert row.count("|") == 4 and "\n" not in row
    assert "RuntimeError: a / b second line with spaces" in row


# --- differences, parameters ---------------------------------------------------------------------


def test_differences_render_the_adapter_deviations_unchanged_and_add_the_new_ones():
    d = section(render(scenario_a()), "Differences")
    for i, dev in enumerate(DEVIATIONS, start=1):
        assert f"| {i} | {dev.topic} | {dev.upstream} | {dev.this_run} |" in d
    assert sr.UPSTREAM_HARDWARE in d
    assert "`README.md:170-199`" in d and "no run at 280 px, 420 px is documented" in d
    assert "`models/vit_encoder.py:64`" in d and "37 x 37" in d  # 518 / 14 per side
    assert "Token grids 20 x 20, 30 x 30 per side at 280 px, 420 px" in d
    assert "[1, 1370, 384]" in d
    assert "L4 (20.0 GiB), L40S (20.0 GiB)" in d
    assert "4 separate Modal jobs" in d


def test_parameters_are_printed_with_their_source():
    p = section(render(scenario_a()), "Parameters")
    assert "| Issue GPU cap (USD) | 4.00 | owner decision 2026-11-25 (4); #55 |" in p
    assert "| Timeout / price per second, L4 | 1000 s / $0.00100000 |" in p
    assert "| Jobs, in order | (280 px, L4), (420 px, L4), (280 px, L40S), (420 px, L40S) |" in p
    assert f"| Training seed | {hr.SEED} |" in p
    assert st.PRICE_SOURCE in p


# --- determinism and form ------------------------------------------------------------------------


def test_render_is_byte_identical_across_runs_and_input_order():
    results = [*scenario_a(), rec(J4, "error", stamp="20260101T000500Z", attempt=2)]
    first = render(results)
    assert render(results) == first
    assert render(list(reversed(results))) == first
    assert shr.render_estimate([baseline_rec()], RESOLUTIONS) == shr.render_estimate(
        [baseline_rec()], RESOLUTIONS
    )


def test_report_has_no_cr_no_absolute_path_no_clock_time():
    text = render([*scenario_a(), rec(J1, "timeout", stamp="20260101T000050Z")])
    assert "\r" not in text and text.endswith("\n") and not text.endswith("\n\n")
    assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text)  # a drive path, not "https://"
    assert "/home/" not in text and "/Users/" not in text and "/tmp/" not in text
    assert not re.search(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", text)  # no date + clock time
    text.encode("utf-8")  # UTF-8 (the Vietnamese draft row)


def test_report_has_the_pinned_sections_in_order():
    text = render(scenario_a())
    titles = re.findall(r"^## (.+)$", text, re.M)
    assert titles == [
        "Parameters",
        "Table",
        "Checks",
        "GPU and cost",
        "Plan 14 draft",
        "Differences",
        "Reproduce",
    ]
    assert shr.REGENERATE_COMMAND in text


def test_report_does_not_depend_on_a_baseline_dir_beyond_its_records():
    # the 392 row and the checks use only the records handed in
    a = shr.render_report(scenario_b(), [baseline_rec()], resolutions=RESOLUTIONS)
    b = shr.render_report(
        scenario_b(),
        [baseline_rec(), baseline_rec(stamp="20240101T000000Z", step=9.0)],
        resolutions=RESOLUTIONS,
    )
    assert a == b  # the older #17 run is not selected (latest ok run wins)


# --- main ---------------------------------------------------------------------------------------


def real_resolution_runs():
    """Records at the frozen resolutions (read from the config), for the main() tests."""
    cfg = load_config(ROOT / "configs" / "round0.yaml")
    mid, top = sorted(cfg.resolutions)[1:]
    return [
        rec((mid, "L4"), stamp="20260101T000100Z"),
        rec((top, "L4"), "oom", stamp="20260101T000200Z"),
        rec((mid, "L40S"), stamp="20260101T000300Z"),
        rec((top, "L40S"), stamp="20260101T000400Z"),
    ]


def test_main_writes_the_same_bytes_twice_and_prints_the_ledger_text(tmp_path, capfd):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    for r in real_resolution_runs():
        st.write_result(results_dir, r)
    out = tmp_path / "out" / "report.md"
    assert shr.main([str(results_dir), str(out)]) == 0
    first_bytes = out.read_bytes()
    first_stdout = capfd.readouterr().out
    assert shr.main([str(results_dir), str(out)]) == 0
    assert out.read_bytes() == first_bytes
    assert capfd.readouterr().out == first_stdout
    assert b"\r" not in first_bytes
    assert "Ledger row for #18" in first_stdout and "| #18 | $4 |" in first_stdout


def test_main_estimate_prints_the_estimate_of_the_real_baseline_and_config(capfd):
    assert shr.main(["--estimate"]) == 0
    out = capfd.readouterr().out
    assert out.splitlines()[0] == "[H] cost estimate before any job"
    cfg = load_config(ROOT / "configs" / "round0.yaml")
    for res in sorted(cfg.resolutions)[1:]:
        assert f"| {res} |" in out
    assert out.count("no point estimate: no L40S measurement exists") == 2
    assert shr.main(["--estimate"]) == 0
    assert capfd.readouterr().out == out


def test_main_usage_and_empty_directory(tmp_path, capsys):
    assert shr.main([]) == 2 and shr.main(["a", "b", "c"]) == 2 and shr.main(["--nope"]) == 2
    (tmp_path / "empty").mkdir()
    assert shr.main([str(tmp_path / "empty"), str(tmp_path / "r.md")]) == 1
    assert "no result files" in capsys.readouterr().err


# --- the committed files ------------------------------------------------------------------------


@pytest.mark.skipif(not REPORT.exists(), reason="the report is generated after the jobs ran")
def test_committed_report_equals_a_fresh_regeneration(monkeypatch):
    monkeypatch.undo()  # the real prices, as in the committed report
    cfg = load_config(ROOT / "configs" / "round0.yaml")
    fresh = shr.render_report(
        st.load_results(RESULTS_DIR),
        st.load_results(ROOT / shr.BASELINE_RESULTS_DIR_TEXT),
        resolutions=list(cfg.resolutions),
    )
    # A Windows checkout with autocrlf may turn LF into CRLF; the committed bytes are LF.
    committed = REPORT.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    assert committed == fresh, f"regenerate with: {shr.REGENERATE_COMMAND}"


@pytest.mark.skipif(not RESULTS_DIR.exists(), reason="the jobs have not run yet")
def test_committed_results_are_consistent_with_the_rules(monkeypatch):
    monkeypatch.undo()
    cfg = load_config(ROOT / "configs" / "round0.yaml")
    results = st.load_results(RESULTS_DIR)
    plan = hr.jobs(list(cfg.resolutions))
    for job in plan:
        found = hr.attempts_of(results, *job)
        assert 1 <= len(found) <= hr.MAX_ATTEMPTS, job
    for r in results:
        assert hr.job_of(r) in plan
        assert hr.classify_outcome(r) in hr.OUTCOMES
        assert r["params"]["seed"] == hr.SEED and r["params"]["steps"] == hr.STEPS
        assert r["timeout_seconds"] == hr.job_timeout(r["gpu"])
    assert hr.spent_usd(results) <= hr.ISSUE_CAP_USD
