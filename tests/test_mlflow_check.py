"""Tests for the logic of the CPU-only MLflow check job (task #19). No Modal call, no network.

Prices are the Modal list prices of ``project1.smoke_test``; every expected value is derived from
those constants and from the constants of ``project1.mlflow_check``. Where a branch needs round
numbers the prices are patched to test-only values (comment at the test).
"""

import json
import math
import re
from pathlib import Path

import pytest

from project1.analysis import mlflow_check as mc
from project1.analysis import smoke_test as st
from project1.core import split
from project1.core.config import load_config
from project1.ops import tracking

ROOT = Path(__file__).resolve().parents[1]
SHA = "0123456789abcdef0123456789abcdef01234567"  # test-only fixture
JOB_FILE = ROOT / "modal_jobs" / "legacy" / "mlflow_check.py"


def cost_record(run_id, cost):
    return {"run_id": run_id, "cost_usd_upper": cost}


def test_cpu_price_is_the_cpu_and_memory_part_of_the_smoke_test_price():
    gpu = next(iter(st.GPU_USD_PER_SECOND))
    expected = st.price_per_second(gpu) - st.GPU_USD_PER_SECOND[gpu]
    assert mc.cpu_price_per_second() == pytest.approx(expected, rel=1e-12)


def test_timeout_is_ceiling_or_cap_over_price_and_a_timeout_costs_at_most_the_share():
    price = mc.cpu_price_per_second()
    assert mc.job_timeout() == min(mc.TIMEOUT_CEILING_S, math.floor(mc.SHARE_USD / price))
    assert mc.worst_case_usd() <= mc.SHARE_USD
    assert mc.PLANNED_LAUNCHES * mc.worst_case_usd() <= mc.JOB_CAP_USD
    assert mc.SHARE_USD == mc.JOB_CAP_USD / mc.PLANNED_LAUNCHES


def test_timeout_follows_the_price_when_the_ceiling_is_not_reached(monkeypatch):
    # test-only prices: 1 USD per core-second, nothing for memory -> price = CPU_CORES USD/s
    monkeypatch.setattr(mc, "CPU_USD_PER_CORE_SECOND", 1.0)
    monkeypatch.setattr(mc, "MEM_USD_PER_GIB_SECOND", 0.0)
    monkeypatch.setattr(mc, "SHARE_USD", 2.0 * st.CPU_CORES)
    assert mc.job_timeout() == 2
    monkeypatch.setattr(mc, "SHARE_USD", 0.5 * st.CPU_CORES)  # buys half a second
    with pytest.raises(ValueError, match="less than 1 second"):
        mc.job_timeout()


def test_launches_are_refused_once_the_cap_would_be_passed(tmp_path):
    results = tmp_path / "results"
    assert mc.launch_refusal(results) is None  # no directory yet
    launches = 0
    while mc.launch_refusal(results) is None:
        launches += 1
        # every launch runs until its timeout: the most it can cost
        st.write_result(results, cost_record(f"launch-{launches}", mc.worst_case_usd()))
        assert launches <= 1000
    assert launches >= 1
    assert st.spent_so_far(results) <= mc.JOB_CAP_USD
    assert st.spent_so_far(results) + mc.worst_case_usd() > mc.JOB_CAP_USD
    assert f"${mc.JOB_CAP_USD:.2f}" in mc.launch_refusal(results)


def test_a_failed_launch_counts_against_the_cap(tmp_path):
    results = tmp_path / "results"
    record = mc.build_record(
        run_id=mc.make_run_id("20260101T000000Z"),
        remote=None,
        error="TimeoutError: took too long",
        wall_seconds=100.0,
        config_sha256=SHA,
        git_commit=SHA,
        git_dirty=False,
    )
    st.write_result(results, record)
    assert record["ok"] is False
    assert record["problems"] == ["TimeoutError: took too long"]
    assert record["mlflow_run_id"] is None
    assert st.spent_so_far(results) == 100.0 * mc.cpu_price_per_second()
    st.write_result(results, cost_record("spent-the-rest", mc.JOB_CAP_USD))
    assert mc.launch_refusal(results) is not None


def test_build_record_of_a_launch_that_returned():
    record = mc.build_record(
        run_id="mlflowcheck-x",
        remote={"mlflow_run_id": "abc", "problems": []},
        error=None,
        wall_seconds=10.0,
        config_sha256=SHA,
        git_commit=SHA,
        git_dirty=True,
    )
    assert record["ok"] is True
    assert record["mlflow_run_id"] == "abc"
    assert record["cost_usd_upper"] == 10.0 * mc.cpu_price_per_second()
    assert record["timeout_seconds"] == mc.job_timeout()
    failed = mc.build_record(
        run_id="mlflowcheck-x",
        remote={"problems": ["boom"]},
        error=None,
        wall_seconds=1.0,
        config_sha256=SHA,
        git_commit=SHA,
        git_dirty=False,
    )
    assert failed["ok"] is False and failed["problems"] == ["boom"]


def test_run_id_has_the_prefix_and_matches_the_run_id_pattern():
    run_id = mc.make_run_id("20260101T000000Z")
    assert run_id.startswith(mc.RUN_ID_PREFIX)
    assert tracking.RUN_ID_PATTERN.match(run_id)


@pytest.fixture
def check_inputs(tmp_path):
    doc = {"format_version": 1, "images": []}  # synthetic split file, no real image id
    doc["sha256"] = split.document_hash(doc)
    split_path = tmp_path / "split.json"
    split_path.write_text(split.render(doc), encoding="utf-8")
    return {
        "runs_dir": tmp_path / "runs",
        "check_dir": tmp_path / "check",
        "config_path": ROOT / "configs" / "round0.yaml",
        "split_path": split_path,
        "run_id": mc.make_run_id("20260101T000000Z"),
        "submodule_commit": SHA,
        "git_commit": SHA,
        "git_dirty": False,
    }


def test_run_check_writes_one_complete_check_run_and_both_experiments(check_inputs):
    first = mc.run_check(**check_inputs)
    assert first["problems"] == []
    second_experiment = tracking.create_experiment(check_inputs["runs_dir"])  # idempotent
    assert second_experiment
    run = tracking.find_run(
        check_inputs["check_dir"],
        check_inputs["run_id"],
        tracking.KIND_CHECK,
        tracking.NO_AGGREGATION,
    )
    assert run.info.run_id == first["mlflow_run_id"]
    config = load_config(check_inputs["config_path"])
    assert run.data.params["seed"] == str(mc.CHECK_SEED)
    assert run.data.params["resolution"] == str(min(config.resolutions))
    assert run.data.params["gpu_type"] == tracking.GPU_NONE
    key = tracking.metric_key(mc.CHECK_METRIC)
    assert run.data.metrics[key] == mc.CHECK_VALUE
    assert run.data.metrics[key + tracking.CI_LOWER_SUFFIX] == mc.CHECK_LOWER
    assert run.data.metrics[key + tracking.CI_UPPER_SUFFIX] == mc.CHECK_UPPER
    # a second launch of the same slot is a new attempt and the first stays
    again = mc.run_check(**check_inputs)
    assert again["mlflow_run_id"] != first["mlflow_run_id"]


def test_render_run_reads_params_metrics_and_config_artifact_from_a_copied_store(
    check_inputs, tmp_path, capsys
):
    import shutil

    mc.run_check(**check_inputs)
    copy = tmp_path / "local-copy"
    shutil.copytree(check_inputs["check_dir"], copy)
    shutil.rmtree(check_inputs["check_dir"])
    tracking.rebase_store(copy)
    text = mc.render_run(copy, check_inputs["run_id"])
    key = tracking.metric_key(mc.CHECK_METRIC)
    assert "status FINISHED" in text
    assert f"{key} = {mc.CHECK_VALUE}" in text
    assert f"{key + tracking.CI_LOWER_SUFFIX} = {mc.CHECK_LOWER}" in text
    assert f"{key + tracking.CI_UPPER_SUFFIX} = {mc.CHECK_UPPER}" in text
    assert "config_hash = " in text and tracking.CONFIG_ARTIFACT in text
    assert str(tmp_path) not in text
    with pytest.raises(LookupError):
        mc.render_run(copy, "no-such-run")
    assert mc.main([str(copy), check_inputs["run_id"]]) == 0
    assert "status FINISHED" in capsys.readouterr().out
    assert mc.main([]) == 2


def test_the_modal_job_is_cpu_only_and_mounts_only_the_mlflow_volume():
    source = JOB_FILE.read_text(encoding="utf-8")
    lookups = re.findall(r"from_name\(([^)]*)\)", source)
    assert lookups == ["MLFLOW_VOLUME"], lookups
    assert "create_if_missing" not in source
    assert not re.search(r"\bgpu\s*=", source)
    assert "timeout=mc.job_timeout()" in source
    assert "launch_refusal" in source
    assert "hssiad" not in source.lower() and "backbones" not in source


def test_result_records_hold_no_absolute_path(check_inputs):
    record = mc.build_record(
        run_id=check_inputs["run_id"],
        remote={"mlflow_run_id": "abc", "problems": []},
        error=None,
        wall_seconds=1.0,
        config_sha256=SHA,
        git_commit=SHA,
        git_dirty=False,
    )
    text = json.dumps(record)
    assert not re.search(r"[A-Za-z]:\\|/home|/mlflow|/Users", text)


def test_ledger_text_lists_every_launch_and_the_spent_upper_bound(tmp_path):
    results = tmp_path / "results"
    st.write_result(results, cost_record("mlflowcheck-a", 0.01))
    st.write_result(results, cost_record("mlflowcheck-b", 0.02))
    text = mc.ledger_text(results, "2026-01-01")
    row = text.splitlines()[-1]
    assert row == (
        f"| #19 | ${mc.JOB_CAP_USD:.2f} | $0.0300 (upper bound, wall-clock) "
        f"| ${mc.JOB_CAP_USD - 0.03:.4f} | 2026-01-01 | mlflowcheck-a, mlflowcheck-b |"
    )
    assert text.splitlines()[0] == "| Issue | Cap | Spent | Remaining | Date | Run-id |"
