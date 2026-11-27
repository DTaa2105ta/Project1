"""Tests for the job rules of ``modal_jobs/train.py`` (task #20; the report tests were removed with
``project1.legacy``, Refs #38).

No Modal call, no torch, no network. Expected values are hand-computed from synthetic records
(test-only fixtures). Prices are patched to round numbers where a cost is checked by hand (L4
0.001 USD/s, no CPU or memory line).
"""

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from project1.core.config import config_hash, load_config
from project1.core.contracts import ContractError, TrainMetadata
from project1.core.contracts.paths import CHECKPOINT_DIR_PATTERN
from project1.core.contracts.provenance import RUN_ID_PATTERN
from project1.ops import cost, run_checks
from project1.ops.submodule import PinStatus
from project1.ops.tracking import RUN_ID_PATTERN as TRACKING_RUN_ID_PATTERN

ROOT = Path(__file__).resolve().parents[2]
JOB_FILE = ROOT / "modal_jobs" / "train.py"
SHA = "0123456789abcdef0123456789abcdef01234567"  # test-only fixture
H64 = "a" * 64


def _load_job():
    spec = importlib.util.spec_from_file_location("train_392_under_test", JOB_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


job = _load_job()


@pytest.fixture
def round_prices(monkeypatch):
    monkeypatch.setitem(cost.GPU_USD_PER_SECOND, "L4", 0.001)
    monkeypatch.setattr(cost, "CPU_USD_PER_CORE_SECOND", 0.0)
    monkeypatch.setattr(cost, "MEM_USD_PER_GIB_SECOND", 0.0)


# --- the rule on the loss ----------------------------------------------------------------------


def test_loss_medians_use_the_window_of_the_fraction():
    losses = [5.0, 3.0, 1.0, 9.0, 9.0, 9.0, 4.0, 2.0, 1.0, 0.5]  # 10 steps, 10% = 1 step
    assert run_checks.check_fraction_count(10, 0.10) == 1
    assert run_checks.loss_medians(losses, 0.10) == (5.0, 0.5, 1)
    # 30% = 3 steps: median of [5, 3, 1] = 3, median of [2, 1, 0.5] = 1
    assert run_checks.loss_medians(losses, 0.30) == (3.0, 1.0, 3)


def test_the_window_is_at_least_one_step_and_rounds_down():
    assert run_checks.check_fraction_count(5, 0.10) == 1  # int(0.5) = 0 -> 1
    assert run_checks.check_fraction_count(25, 0.10) == 2  # int(2.5) = 2
    with pytest.raises(ValueError):
        run_checks.loss_medians([], 0.1)


def test_median_of_an_even_window_is_the_mean_of_the_two_middle_values():
    losses = [4.0, 2.0, 0.0, 0.0, 1.0, 3.0, 9.0, 9.0, 9.0, 9.0]  # window 20% = 2 steps
    assert run_checks.loss_medians(losses, 0.2) == (3.0, 9.0, 2)


def test_decrease_rule_is_strict():
    assert run_checks.loss_decreased([1.0, 0.9, 0.5, 0.4], 0.25)
    assert not run_checks.loss_decreased([1.0, 0.9, 0.9, 1.0], 0.25)  # equal medians: flat
    assert not run_checks.loss_decreased([0.5, 0.9, 0.9, 1.0], 0.25)  # increasing


# --- the checks before any step ----------------------------------------------------------------


@pytest.fixture
def frozen(tmp_path):
    """Copies of the frozen config, its recorded hash and split.json to damage."""
    for name in ("round0.yaml", "round0.sha256"):
        shutil.copy(ROOT / "configs" / name, tmp_path / name)
    shutil.copy(ROOT / "split.json", tmp_path / "split.json")
    return tmp_path


def run_preflight(folder, seed=9):
    return job.preflight(
        folder / "round0.yaml", folder / "round0.sha256", folder / "split.json", seed
    )


def test_preflight_passes_on_the_committed_files_and_reports_both_hashes():
    info, config = job.preflight(job.CONFIG_PATH, job.HASH_PATH, job.SPLIT_PATH, 9)
    assert info["config_hash"] == config_hash(config) == job.HASH_PATH.read_text().strip()
    assert info["split_hash"] == json.loads(job.SPLIT_PATH.read_text(encoding="utf-8"))["sha256"]
    assert info["seed"] == 9 and info["split_seed"] == config.split.seed
    assert info["resolution"] == min(config.resolutions)


def test_a_wrong_recorded_config_hash_stops_the_job(frozen):
    (frozen / "round0.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(job.PreflightError, match="differs from the recorded frozen hash"):
        run_preflight(frozen)


def test_a_changed_frozen_value_stops_the_job(frozen):
    text = (frozen / "round0.yaml").read_text(encoding="utf-8")
    changed = re.sub(r"(seed:\s*)42", r"\g<1>43", text, count=1)
    assert changed != text
    (frozen / "round0.yaml").write_text(changed, encoding="utf-8")
    with pytest.raises(job.PreflightError, match="differs from the recorded frozen hash"):
        run_preflight(frozen)


def test_a_split_file_whose_hash_does_not_verify_stops_the_job(frozen):
    doc = json.loads((frozen / "split.json").read_text(encoding="utf-8"))
    doc["sha256"] = "0" * 64
    (frozen / "split.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(job.PreflightError, match="split.json does not verify"):
        run_preflight(frozen)


def test_the_seed_must_be_an_integer_and_not_split_seed(frozen):
    split_seed = load_config(frozen / "round0.yaml").split.seed
    for bad in (None, True, "9", 9.0):
        with pytest.raises(job.PreflightError, match="integer"):
            run_preflight(frozen, bad)
    with pytest.raises(job.PreflightError, match="equals split.seed"):
        run_preflight(frozen, split_seed)


# --- the stop rule: no checkpoint for a NaN or flat loss ---------------------------------------


def train_result(losses, finite=True, nonfinite_step=None):
    return {"losses": losses, "loss_all_finite": finite, "nonfinite_step": nonfinite_step}


class FakeSaver:
    def __init__(self):
        self.calls = []

    def __call__(self, directory: Path) -> None:
        self.calls.append(directory)
        directory.mkdir(parents=True)
        (directory / "model.pt").write_bytes(b"x")


def test_a_good_run_passes_and_the_checkpoint_is_saved(tmp_path):
    saver = FakeSaver()
    losses = [1.0 - 0.01 * i for i in range(100)]
    run_dir = tmp_path / "checkpoints" / "r1"
    assert job.finalize_training(train_result(losses), 100, run_dir, saver) == []
    assert (run_dir / "model.pt").is_file() and saver.calls == [run_dir]


def test_an_injected_nan_loss_stops_the_job_with_no_checkpoint_file(tmp_path):
    losses = [1.0, 0.9, float("nan")]
    run_dir = tmp_path / "checkpoints" / "r1"
    saver = FakeSaver()
    problems = job.finalize_training(
        train_result(losses, finite=False, nonfinite_step=2), 100, run_dir, saver
    )
    assert problems == ["non-finite loss at step 3"]
    assert saver.calls == [] and not run_dir.exists() and not run_dir.parent.exists()


def test_an_inf_loss_in_the_list_also_stops_the_job(tmp_path):
    saver = FakeSaver()
    problems = job.finalize_training(
        train_result([1.0, float("inf"), 0.5]), 3, tmp_path / "r", saver
    )
    assert problems and saver.calls == []


def test_an_injected_flat_loss_stops_the_job_with_no_checkpoint_file(tmp_path):
    run_dir = tmp_path / "checkpoints" / "r1"
    saver = FakeSaver()
    problems = job.finalize_training(train_result([0.7] * 100), 100, run_dir, saver)
    assert len(problems) == 1 and "did not decrease" in problems[0]
    assert saver.calls == [] and not run_dir.parent.exists()


def test_an_increasing_loss_and_a_short_run_stop_the_job(tmp_path):
    saver = FakeSaver()
    rising = [0.1 + 0.01 * i for i in range(100)]
    assert job.finalize_training(train_result(rising), 100, tmp_path / "a", saver)
    assert job.finalize_training(train_result([1.0, 0.5]), 100, tmp_path / "b", saver) == [
        "only 2 of 100 steps ran"
    ]
    assert saver.calls == []


# --- parameters, ids, timeouts, refusals -------------------------------------------------------


def test_the_run_id_matches_both_patterns_and_the_checkpoint_path_holds_it():
    run_id = job.make_run_id("20260101T000000Z", "L4", "dinov2reg_vit_small_14", 392)
    assert run_id == "baseline392-20260101T000000Z-l4-small"
    assert RUN_ID_PATTERN.match(run_id) and TRACKING_RUN_ID_PATTERN.match(run_id)
    assert run_id in CHECKPOINT_DIR_PATTERN.format(run_id=run_id)


def test_train_timeout_is_cap_over_the_price_and_a_timeout_costs_at_most_the_cap():
    price = cost.price_per_second(job.GPU)
    assert job.train_timeout_s() == int(job.ISSUE_CAP_USD / price)
    assert cost.cost_usd(job.train_timeout_s(), job.GPU) <= job.ISSUE_CAP_USD


def test_loadback_timeout_comes_from_the_remaining_cap(round_prices, monkeypatch):
    monkeypatch.setattr(job, "ISSUE_CAP_USD", 3.0)
    monkeypatch.setattr(job, "LOADBACK_TIMEOUT_CEILING_S", 600)
    assert job.loadback_timeout_s(0.0) == 600  # ceiling: 3000 s would fit
    assert job.loadback_timeout_s(2.8) == 200  # 0.2 USD left at 0.001 USD/s
    assert job.loadback_timeout_s(3.0) == 0
    assert job.loadback_timeout_s(3.5) == 0


def test_the_parameters_are_the_ones_of_the_issue():
    assert job.BACKBONE == "dinov2reg_vit_small_14" and job.GPU == "L4"
    assert job.TRAIN_STEPS == 10000 and job.ISSUE_CAP_USD == 3.0
    assert job.CUDA_ALLOC_CONF == "expandable_segments:True"
    assert job.LR_SCHEDULE["final_ratio"] == 1.0 and job.LR_SCHEDULE["warmup_iters"] == 100
    assert job.LOADBACK_TOLERANCE == 0.0 and job.LOSS_CHECK_FRACTION == 0.10
    params = job.run_parameters(9, 392, 42)
    assert params["seed"] == 9 and params["split_seed"] == 42 and params["steps"] == 10000


def synthetic_smoke(step=0.5, res=140):
    return {
        "ok": True,
        "gpu": job.GPU,
        "backbone": job.BACKBONE,
        "run_id": "smoke-A",
        "data": {"resolution": res},
        "train": {"step_seconds": {"median": step}},
    }


def test_the_estimate_is_steps_times_the_measured_step_time_and_price(round_prices):
    # 0.5 s/step x 10000 steps x 0.001 USD/s = 5 USD (test-only prices)
    assert job.estimate_usd([synthetic_smoke(0.5)], 140) == pytest.approx(5.0)
    assert job.estimate_usd([synthetic_smoke(0.5)], 280) is None  # another resolution
    assert job.estimate_usd([], 140) is None


def test_train_refusal_rules(tmp_path, round_prices, monkeypatch):
    monkeypatch.setattr(job, "ISSUE_CAP_USD", 3.0)
    results = tmp_path / "results"
    assert job.train_refusal(results, 1.2) is None
    assert "no estimate" in job.train_refusal(results, None)
    assert "does not fit" in job.train_refusal(results, 3.5)
    job.write_record(results, {"run_id": "baseline-A", "job": "train", "cost_usd_upper": 0.1})
    assert "a training result exists" in job.train_refusal(results, 1.2)


def test_loadback_refusal_rules(tmp_path, round_prices, monkeypatch):
    monkeypatch.setattr(job, "ISSUE_CAP_USD", 3.0)
    results = tmp_path / "results"
    assert "no successful training result" in job.loadback_refusal(results, "baseline-A")
    ok = {"run_id": "baseline-A", "job": "train", "ok": True, "cost_usd_upper": 1.0}
    job.write_record(results, ok)
    assert job.loadback_refusal(results, "baseline-A") is None
    assert "no successful training result" in job.loadback_refusal(results, "baseline-B")
    job.write_record(results, {"run_id": "baseline-A", "job": "loadback", "cost_usd_upper": 0.1})
    assert "a load-back result exists" in job.loadback_refusal(results, "baseline-A")


def test_loadback_is_refused_when_too_little_of_the_cap_is_left(
    tmp_path, round_prices, monkeypatch
):
    monkeypatch.setattr(job, "ISSUE_CAP_USD", 3.0)
    results = tmp_path / "results"
    job.write_record(
        results, {"run_id": "baseline-A", "job": "train", "ok": True, "cost_usd_upper": 2.95}
    )
    assert "remaining cap" in job.loadback_refusal(results, "baseline-A")


# --- records -----------------------------------------------------------------------------------


def make_record(job_name="train", remote="default", **over):
    remote = {"seconds": 100.0, "ok": True, "problems": []} if remote == "default" else remote
    args = {
        "run_id": "baseline140-20260101T000000Z-l4-small",
        "params": {"seed": 9},
        "config_sha256": H64,
        "submodule_commit": SHA,
        "git_commit": SHA,
        "git_dirty": False,
        "timeout_seconds": 1000,
        "wall_seconds": 120.0,
    }
    args.update(over)
    return job.build_record(job_name, remote, **args)


def test_a_record_carries_the_cost_fields(round_prices):
    record = make_record()
    assert record["gpu_hours"] == pytest.approx(100.0 / 3600)
    assert record["cost_usd_in_container"] == pytest.approx(0.1)  # 100 s x 0.001
    assert record["cost_usd_upper"] == pytest.approx(0.12)  # 120 s x 0.001
    assert record["job"] == "train" and record["gpu"] == "L4"


def test_a_lost_call_is_a_failed_record_that_still_counts_against_the_cap(round_prices):
    record = make_record(remote=None, error="TimeoutError: took too long")
    assert record["ok"] is False and record["problems"] == ["TimeoutError: took too long"]
    assert record["seconds"] is None and record["cost_usd_in_container"] is None
    assert record["cost_usd_upper"] == pytest.approx(0.12)


def test_records_are_written_once_under_distinct_names(tmp_path):
    train_path = job.write_record(tmp_path, make_record("train"))
    back_path = job.write_record(tmp_path, make_record("loadback"))
    assert train_path.name == "baseline140-20260101T000000Z-l4-small.json"
    assert back_path.name == "baseline140-20260101T000000Z-l4-small.loadback.json"
    assert b"\r" not in train_path.read_bytes()
    with pytest.raises(FileExistsError):
        job.write_record(tmp_path, make_record("train"))


def test_train_metadata_fields_are_the_contract_fields():
    # the job builds TrainMetadata with these keyword names; a renamed contract field fails here
    assert {"seed", "backbone", "steps", "gpu_type", "cuda_alloc_conf", "checkpoint"} <= set(
        TrainMetadata.model_fields
    )
    assert ContractError  # imported for the contract reader the load-back job uses


# --- the local entrypoints, with a fake remote function ---------------------------------------


class FakeFunction:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []

    def remote(self, params):
        self.calls.append(params)
        if self.error:
            raise self.error
        return self.result


def train_remote_result():
    return {
        "ok": True,
        "problems": [],
        "seconds": 10.0,
        "checkpoint": {"path": "checkpoints/x/model.pt", "bytes": 1, "sha256": "d" * 64},
        "fixed_batch": {"ids": ["a"], "loss": 0.25, "mode": "eval"},
    }


@pytest.fixture
def local_job(tmp_path, monkeypatch, round_prices):
    monkeypatch.setattr(job, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(job, "REPO_ROOT", ROOT)
    # CI does not check out the submodule: the pin check is isolated, a passing status by default
    monkeypatch.setattr(job, "check_submodule", lambda root: PinStatus(recorded="a" * 40))
    return job


def test_the_training_entrypoint_launches_nothing_if_the_submodule_check_reports_a_problem(
    local_job, monkeypatch
):
    fake = FakeFunction(train_remote_result())
    monkeypatch.setattr(job, "train", fake)
    monkeypatch.setattr(job, "estimate_usd", lambda *a, **k: 1.2)
    monkeypatch.setattr(
        job, "check_submodule", lambda root: PinStatus(problems=["submodule not checked out"])
    )
    with pytest.raises(SystemExit):
        job.train_baseline(9, dry_run=False)
    assert fake.calls == [] and not job.RESULTS_DIR.exists()


def test_the_training_entrypoint_launches_once_and_writes_the_record(local_job, monkeypatch):
    fake = FakeFunction(train_remote_result())
    monkeypatch.setattr(job, "train", fake)
    monkeypatch.setattr(job, "estimate_usd", lambda *a, **k: 1.2)
    job.train_baseline(9, dry_run=False)
    assert len(fake.calls) == 1
    params = fake.calls[0]
    assert params["seed"] == 9 and params["split_seed"] == 42 and params["steps"] == 10000
    assert params["resolution"] == 392 and RUN_ID_PATTERN.match(params["run_id"])
    (path,) = job.RESULTS_DIR.glob("*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert (
        record["job"] == "train" and record["ok"] and record["split_hash"] == params["split_hash"]
    )
    assert record["preflight"]["config_ok"] and record["params"]["seed"] == 9
    # the second call is refused: a training result exists
    with pytest.raises(SystemExit):
        job.train_baseline(9, dry_run=False)
    assert len(fake.calls) == 1


def test_the_training_entrypoint_refuses_the_split_seed_and_launches_nothing(
    local_job, monkeypatch
):
    fake = FakeFunction(train_remote_result())
    monkeypatch.setattr(job, "train", fake)
    with pytest.raises(SystemExit):
        job.train_baseline(42, dry_run=False)
    assert fake.calls == [] and not job.RESULTS_DIR.exists()


def test_the_dry_run_launches_nothing(local_job, monkeypatch):
    fake = FakeFunction(train_remote_result())
    monkeypatch.setattr(job, "train", fake)
    monkeypatch.setattr(job, "estimate_usd", lambda *a, **k: 1.2)
    job.train_baseline(9, dry_run=True)
    assert fake.calls == [] and not job.RESULTS_DIR.exists()


def test_a_lost_client_still_writes_a_failed_record(local_job, monkeypatch):
    monkeypatch.setattr(job, "train", FakeFunction(error=ConnectionError("lost")))
    monkeypatch.setattr(job, "estimate_usd", lambda *a, **k: 1.2)
    with pytest.raises(SystemExit):
        job.train_baseline(9, dry_run=False)
    (path,) = job.RESULTS_DIR.glob("*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["ok"] is False and "ConnectionError" in record["problems"][0]


def test_the_loadback_entrypoint_reads_the_training_record_and_writes_its_own(
    local_job, monkeypatch
):
    monkeypatch.setattr(job, "train", FakeFunction(train_remote_result()))
    monkeypatch.setattr(job, "estimate_usd", lambda *a, **k: 1.2)
    job.train_baseline(9, dry_run=False)
    (train_path,) = job.RESULTS_DIR.glob("*.json")
    run_id = json.loads(train_path.read_text(encoding="utf-8"))["run_id"]
    back = FakeFunction(
        {
            "ok": True,
            "problems": [],
            "seconds": 5.0,
            "recomputed_loss": 0.25,
            "saved_loss": 0.25,
            "equal": True,
        }
    )
    monkeypatch.setattr(job, "loadback_job", back)
    job.load_back(run_id, 9)
    assert back.calls[0]["train_record_loss"] == 0.25 and back.calls[0]["seed"] == 9
    assert (job.RESULTS_DIR / f"{run_id}.loadback.json").is_file()
    with pytest.raises(SystemExit):  # a second load-back needs the owner
        job.load_back(run_id, 9)
    assert len(back.calls) == 1


def test_the_loadback_entrypoint_refuses_another_seed(local_job, monkeypatch):
    monkeypatch.setattr(job, "train", FakeFunction(train_remote_result()))
    monkeypatch.setattr(job, "estimate_usd", lambda *a, **k: 1.2)
    job.train_baseline(9, dry_run=False)
    (train_path,) = job.RESULTS_DIR.glob("*.json")
    run_id = json.loads(train_path.read_text(encoding="utf-8"))["run_id"]
    back = FakeFunction({"ok": True, "problems": [], "seconds": 5.0})
    monkeypatch.setattr(job, "loadback_job", back)
    with pytest.raises(SystemExit):
        job.load_back(run_id, 10)
    assert back.calls == []
