"""Tests for the torch-free helpers of the 392 px smoke test (task #17)."""

import json
import math
from types import SimpleNamespace

import pytest

from project1.smoke_test import (
    CPU_CORES,
    CPU_USD_PER_CORE_SECOND,
    GPU_USD_PER_SECOND,
    ISSUE_CAP_USD,
    MEM_USD_PER_GIB_SECOND,
    MEMORY_GIB,
    TIMEOUT_CEILING_S,
    all_finite,
    can_launch,
    cost_usd,
    make_run_id,
    pick_dev_ids,
    price_per_second,
    render_results_table,
    spent_so_far,
    summarize_seconds,
    timeout_for,
)


def sample(id_, cls, label):
    return SimpleNamespace(id=id_, class_name=cls, label=label)


# --- cost and budget ---------------------------------------------------------------------------


def test_price_per_second_adds_gpu_cpu_and_memory_lines():
    # hand-computed: 1.0 + 2 cores * 0.5 + 4 GiB * 0.25 = 2.25 with made-up unit prices
    assert price_per_second("T4", cpu_cores=0, memory_gib=0) == GPU_USD_PER_SECOND["T4"]
    expected = GPU_USD_PER_SECOND["L4"] + 2 * CPU_USD_PER_CORE_SECOND + 4 * MEM_USD_PER_GIB_SECOND
    assert price_per_second("L4", cpu_cores=2, memory_gib=4) == pytest.approx(expected)


def test_price_per_second_unknown_gpu_is_an_error():
    with pytest.raises(KeyError):
        price_per_second("H100-not-listed")


def test_cost_usd_is_seconds_times_price():
    assert cost_usd(0, "T4") == 0
    assert cost_usd(100, "T4") == pytest.approx(100 * price_per_second("T4"))


def test_timeout_never_exceeds_ceiling_or_share():
    for gpu in GPU_USD_PER_SECOND:
        t = timeout_for(gpu, ISSUE_CAP_USD / 4)
        assert 0 < t <= TIMEOUT_CEILING_S
        # a job that runs into its timeout costs at most its share
        assert cost_usd(t, gpu) <= ISSUE_CAP_USD / 4 + 1e-9


def test_timeout_is_cap_driven_when_share_is_small():
    price = price_per_second("T4", CPU_CORES, MEMORY_GIB)
    share = 10 * price  # exactly 10 seconds worth
    assert timeout_for("T4", share) in (9, 10)  # floor; 10 unless float rounding lands below
    assert timeout_for("T4", 0.0) == 0


def test_can_launch_boundaries():
    assert can_launch(0.0, 3.0, cap_usd=3.0)  # exactly at the cap is allowed
    assert not can_launch(0.01, 3.0, cap_usd=3.0)
    assert can_launch(2.5, 0.5, cap_usd=3.0)
    assert not can_launch(3.0, 0.0001, cap_usd=3.0)


def test_spent_so_far_sums_upper_costs_and_handles_missing_dir(tmp_path):
    assert spent_so_far(tmp_path / "nope") == 0.0
    (tmp_path / "a.json").write_text(json.dumps({"cost_usd_upper": 0.25}))
    (tmp_path / "b.json").write_text(json.dumps({"cost_usd_upper": 0.5}))
    (tmp_path / "c.json").write_text(json.dumps({"ok": False}))  # no cost field -> 0
    assert spent_so_far(tmp_path) == pytest.approx(0.75)


# --- dev image choice --------------------------------------------------------------------------


def test_pick_dev_ids_takes_first_per_class_and_label_in_sorted_order():
    samples = [
        sample("c2/test/good/b.png", "c2", 0),
        sample("c1/test/defective/z.png", "c1", 1),
        sample("c1/test/defective/a.png", "c1", 1),
        sample("c1/test/defective/m.png", "c1", 1),
        sample("c1/test/good/q.png", "c1", 0),
        sample("c2/test/good/a.png", "c2", 0),
    ]
    pick = pick_dev_ids(samples, 2)
    assert pick.ids == (
        "c1/test/good/q.png",  # group (c1, 0): only one image, contributes it
        "c1/test/defective/a.png",
        "c1/test/defective/m.png",
        "c2/test/good/a.png",
        "c2/test/good/b.png",
    )
    assert pick.per_group == 2


def test_pick_dev_ids_is_independent_of_input_order():
    samples = [sample(f"c1/test/good/{i}.png", "c1", 0) for i in "dcba"]
    assert pick_dev_ids(samples, 2).ids == pick_dev_ids(list(reversed(samples)), 2).ids
    assert pick_dev_ids(samples, 2).ids == ("c1/test/good/a.png", "c1/test/good/b.png")


def test_pick_dev_ids_rejects_bad_count_and_handles_empty():
    with pytest.raises(ValueError):
        pick_dev_ids([], 0)
    assert pick_dev_ids([], 2).ids == ()


# --- timing summary and finiteness -------------------------------------------------------------


def test_summarize_seconds_hand_computed():
    s = summarize_seconds([5.0, 1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 5
    assert s["mean"] == 3.0 and s["median"] == 3.0
    assert s["min"] == 1.0 and s["max"] == 5.0
    assert s["p90"] == 5.0  # nearest rank: ceil(0.9 * 5) = 5th smallest


def test_summarize_seconds_even_count_and_p90_rank():
    s = summarize_seconds(list(range(1, 11)))  # 1..10
    assert s["median"] == 5.5
    assert s["p90"] == 9  # ceil(0.9 * 10) = 9th smallest


def test_summarize_seconds_skips_warmup_and_rejects_empty():
    s = summarize_seconds([100.0, 100.0, 1.0, 3.0], skip=2)
    assert s["n"] == 2 and s["mean"] == 2.0 and s["max"] == 3.0
    with pytest.raises(ValueError):
        summarize_seconds([1.0, 2.0], skip=2)
    with pytest.raises(ValueError):
        summarize_seconds([])


def test_summarize_seconds_single_value():
    s = summarize_seconds([0.5])
    assert s["median"] == s["p90"] == s["min"] == s["max"] == 0.5


def test_all_finite():
    assert all_finite([])
    assert all_finite([0.0, -1.5, 1e300])
    assert not all_finite([1.0, math.nan])
    assert not all_finite([math.inf])
    assert not all_finite([-math.inf, 1.0])


# --- run id and table --------------------------------------------------------------------------


def test_make_run_id():
    assert (
        make_run_id("20261125T101500Z", "L4", "dinov2reg_vit_small_14")
        == "smoke392-20261125T101500Z-l4-small"
    )
    assert make_run_id("S", "T4", "dinov2reg_vit_base_14").endswith("-t4-base")


def _result(ok=True):
    return {
        "ok": ok,
        "run_id": "smoke392-X-l4-small",
        "gpu": "L4",
        "backbone": "dinov2reg_vit_small_14",
        "gpu_hours": 0.0123,
        "cost_usd_in_container": 0.0123,
        "cost_usd_upper": 0.0456,
        "train": {
            "steps": 300,
            "step_seconds": {"median": 0.25, "p90": 0.3},
            "data_wait_seconds": {"median": 0.01},
            "peak_alloc_mib": 4096.4,
            "peak_reserved_mib": 5000.0,
        },
        "inference": {
            "seconds_per_image": {"median": 0.0123},
            "peak_alloc_mib": 900.0,
        },
    }


def test_render_results_table_has_one_row_per_successful_result():
    table = render_results_table([_result(), _result(ok=False)])
    lines = table.splitlines()
    assert len(lines) == 3  # header, separator, one successful row
    assert lines[0].count("|") == lines[1].count("|") == lines[2].count("|")
    assert "smoke392-X-l4-small" in lines[2]
    assert "0.250" in lines[2] and "4096 / 5000" in lines[2] and "0.0123" in lines[2]
    assert "$0.012 / $0.046" in lines[2]
