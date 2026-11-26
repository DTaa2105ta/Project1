"""Tests for the job logic of ``modal_jobs/train_392.py`` and the generated report (task #20).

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

from project1.analysis import baseline_report as br
from project1.analysis import smoke_test as st
from project1.analysis.dinomaly2_check import PinStatus
from project1.core.config import config_hash, load_config
from project1.core.contracts import ContractError, TrainMetadata
from project1.core.contracts.paths import CHECKPOINT_DIR_PATTERN
from project1.core.contracts.provenance import RUN_ID_PATTERN
from project1.model.dinomaly2_adapter import DEVIATIONS
from project1.ops import cost
from project1.ops.tracking import RUN_ID_PATTERN as TRACKING_RUN_ID_PATTERN

ROOT = Path(__file__).resolve().parent.parent
JOB_FILE = ROOT / "modal_jobs" / "train.py"
RESULTS_DIR = ROOT / "reports" / "baseline_392" / "results"
REPORT = ROOT / "reports" / "baseline_392" / "report.md"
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
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "L4", 0.001)
    monkeypatch.setattr(cost, "CPU_USD_PER_CORE_SECOND", 0.0)
    monkeypatch.setattr(cost, "MEM_USD_PER_GIB_SECOND", 0.0)


# --- the rule on the loss ----------------------------------------------------------------------


def test_loss_medians_use_the_window_of_the_fraction():
    losses = [5.0, 3.0, 1.0, 9.0, 9.0, 9.0, 4.0, 2.0, 1.0, 0.5]  # 10 steps, 10% = 1 step
    assert br.check_fraction_count(10, 0.10) == 1
    assert br.loss_medians(losses, 0.10) == (5.0, 0.5, 1)
    # 30% = 3 steps: median of [5, 3, 1] = 3, median of [2, 1, 0.5] = 1
    assert br.loss_medians(losses, 0.30) == (3.0, 1.0, 3)


def test_the_window_is_at_least_one_step_and_rounds_down():
    assert br.check_fraction_count(5, 0.10) == 1  # int(0.5) = 0 -> 1
    assert br.check_fraction_count(25, 0.10) == 2  # int(2.5) = 2
    with pytest.raises(ValueError):
        br.loss_medians([], 0.1)


def test_median_of_an_even_window_is_the_mean_of_the_two_middle_values():
    losses = [4.0, 2.0, 0.0, 0.0, 1.0, 3.0, 9.0, 9.0, 9.0, 9.0]  # window 20% = 2 steps
    assert br.loss_medians(losses, 0.2) == (3.0, 9.0, 2)


def test_decrease_rule_is_strict():
    assert br.loss_decreased([1.0, 0.9, 0.5, 0.4], 0.25)
    assert not br.loss_decreased([1.0, 0.9, 0.9, 1.0], 0.25)  # equal medians: flat
    assert not br.loss_decreased([0.5, 0.9, 0.9, 1.0], 0.25)  # increasing


def test_milestone_steps_are_one_based_unique_and_end_at_the_last_step():
    assert br.milestone_steps(10000) == [
        1,
        1000,
        2000,
        3000,
        4000,
        5000,
        6000,
        7000,
        8000,
        9000,
        10000,
    ]
    assert br.milestone_steps(5, parts=10) == [1, 2, 3, 4, 5]


def test_cap_statement_flips_exactly_at_the_cap():
    assert br.cap_statement(2.0, 3.0).startswith("within cap")
    assert br.cap_statement(3.0, 3.0).startswith("within cap")  # not above the cap
    over = br.cap_statement(3.5, 3.0)
    assert "EXCEEDS the cap by $0.500" in over


def test_loss_equality_under_the_tolerance_rule():
    assert br.losses_equal(0.25, 0.25, 0.0)
    assert not br.losses_equal(0.25, 0.25000003, 0.0)
    assert br.losses_equal(0.25, 0.26, 0.0100001)


def test_seed_keys_find_every_seed_key():
    assert br.seed_keys({"split": {"seed": 42, "ratio": {"dev": 0.6}}, "resolutions": [1]}) == [
        "split.seed"
    ]
    assert br.seed_keys({"training_seed": 9, "split": {"seed": 1}}) == [
        "split.seed",
        "training_seed",
    ]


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


def test_the_frozen_config_has_no_training_seed_key():
    config = load_config(ROOT / "configs" / "round0.yaml")
    assert br.seed_keys(config.model_dump(mode="json")) == ["split.seed"]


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
    price = st.price_per_second(job.GPU)
    assert job.train_timeout_s() == int(job.ISSUE_CAP_USD / price)
    assert st.cost_usd(job.train_timeout_s(), job.GPU) <= job.ISSUE_CAP_USD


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
    st.write_result(results, {"run_id": "baseline-A", "job": "train", "cost_usd_upper": 0.1})
    assert "a training result exists" in job.train_refusal(results, 1.2)


def test_loadback_refusal_rules(tmp_path, round_prices, monkeypatch):
    monkeypatch.setattr(job, "ISSUE_CAP_USD", 3.0)
    results = tmp_path / "results"
    assert "no successful training result" in job.loadback_refusal(results, "baseline-A")
    ok = {"run_id": "baseline-A", "job": "train", "ok": True, "cost_usd_upper": 1.0}
    st.write_result(results, ok)
    assert job.loadback_refusal(results, "baseline-A") is None
    assert "no successful training result" in job.loadback_refusal(results, "baseline-B")
    job.write_record(results, {"run_id": "baseline-A", "job": "loadback", "cost_usd_upper": 0.1})
    assert "a load-back result exists" in job.loadback_refusal(results, "baseline-A")


def test_loadback_is_refused_when_too_little_of_the_cap_is_left(
    tmp_path, round_prices, monkeypatch
):
    monkeypatch.setattr(job, "ISSUE_CAP_USD", 3.0)
    results = tmp_path / "results"
    st.write_result(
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


# --- the report --------------------------------------------------------------------------------


def synthetic_train(
    stamp="20260101T000000Z", ok=True, steps=20, losses=None, cost=0.5, cap=3.0, seed=9
):
    """A training record shaped like the one the job writes (test-only fixture)."""
    run_id = f"baseline140-{stamp}-l4-small"
    losses = losses if losses is not None else [1.0 - 0.04 * i for i in range(steps)]
    record = {
        "job": "train",
        "run_id": run_id,
        "ok": ok,
        "problems": [] if ok else ["the loss did not decrease: test"],
        "gpu": "L4",
        "backbone": "dinov2reg_vit_small_14",
        "params": {
            "run_id": run_id,
            "seed": seed,
            "split_seed": 42,
            "resolution": 140,
            "steps": steps,
            "lr_schedule": {"final_ratio": 1.0, "warmup_iters": 100, "schedule_iters": 40000},
            "cuda_alloc_conf": "expandable_segments:True",
            "cap_usd": cap,
            "batch_size": 16,
            "num_workers": 4,
            "dropout": 0.4,
            "ll_ratio": 0.9,
            "ll_factor": 0.1,
            "loss_ramp_iters": 1000,
            "grad_clip_norm": 0.1,
            "loss_check_fraction": 0.1,
            "loadback_batch_rule": "the first BATCH_SIZE train ids in sorted order",
            "loadback_tolerance": 0.0,
        },
        "config_sha256": H64,
        "split_hash": "b" * 64,
        "submodule_commit": SHA,
        "project_git_commit": SHA,
        "project_git_dirty": False,
        "timeout_seconds": 3000,
        "wall_seconds": 1000.0 * cost,
        "seconds": 900.0 * cost,
        "gpu_hours": 900.0 * cost / 3600,
        "cost_usd_in_container": 0.9 * cost,
        "cost_usd_upper": cost,
        "preflight": {"config_ok": True, "split_ok": True},
        "preflight_container": {"config_ok": True, "split_ok": True},
        "versions": {
            "python": "3.12.0",
            "torch": "2.9.0+cu128",
            "torchvision": "0.24.0+cu128",
            "numpy": "2.5.5",
            "gpu": "NVIDIA L4",
        },
        "gpu_total_mib": 22000.0,
        "holdout_log_exists": False,
        "data": {
            "train_images": 8,
            "per_class": {"Casting_class1": 3, "Casting_class2": 3, "Casting_class3": 2},
            "all_train_good": True,
            "none_in_split": True,
        },
        "train": {
            "steps": len(losses),
            "steps_requested": steps,
            "batch_size": 16,
            "losses": losses,
            "loss_all_finite": True,
            "nonfinite_step": None,
        },
        "mlflow": {"mlflow_run_id": "c" * 32, "store": "project1-mlflow:runs"},
    }
    if ok:
        record["checkpoint"] = {
            "path": f"checkpoints/{run_id}/model.pt",
            "bytes": 1234,
            "sha256": "d" * 64,
        }
        record["fixed_batch"] = {"ids": ["a"], "loss": 0.25, "mode": "eval"}
    return record


def synthetic_loadback(run_id, saved=0.25, recomputed=0.25, cost=0.1, seed=9):
    return {
        "job": "loadback",
        "run_id": run_id,
        "ok": saved == recomputed,
        "problems": [],
        "gpu": "L4",
        "params": {},
        "timeout_seconds": 600,
        "wall_seconds": 1000.0 * cost,
        "seconds": 900.0 * cost,
        "gpu_hours": 900.0 * cost / 3600,
        "cost_usd_in_container": 0.9 * cost,
        "cost_usd_upper": cost,
        "metadata_read_ok": True,
        "metadata": {"seed": seed, "run_id": run_id},
        "checkpoint_sha256_matches": True,
        "batch_ids": ["a", "b"],
        "saved_loss": saved,
        "train_record_loss": saved,
        "recomputed_loss": recomputed,
        "tolerance": 0.0,
        "equal": saved == recomputed,
    }


def render(results, **over):
    args = {
        "split_seed": 42,
        "config_dump": {"split": {"seed": 42}, "resolutions": [140]},
        "config_hash": H64,
        "recorded_hash": H64,
    }
    args.update(over)
    return br.render_report(results, **args)


@pytest.fixture
def results():
    train = synthetic_train()
    return [train, synthetic_loadback(train["run_id"])]


def test_render_is_byte_identical_and_independent_of_the_input_order(results):
    first = render(results)
    assert render(results) == first
    assert render(list(reversed(results))) == first


def test_report_has_no_cr_no_absolute_path_and_no_clock_time(results):
    text = render(results)
    assert "\r" not in text and text.endswith("\n")
    assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]|/Users/|/home/|/root/", text)
    assert not re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", text)


def test_where_this_run_differs_has_one_row_per_deviation_and_per_run_parameter(results):
    text = render(results)
    section = text.split("## 6. Where this run differs")[1].split("\n## ")[0]
    assert "| setting | published [P] | used |" in section
    for d in DEVIATIONS:
        assert d.topic in section and d.this_run in section
    rows = [line for line in section.splitlines() if re.match(r"\| \d+\. ", line)]
    assert len(rows) == len(DEVIATIONS) + len(br._run_parameter_rows(results[0]))
    assert "Training length (run parameter)" in section and "40000" in section
    assert "Learning-rate schedule (run parameter)" in section
    assert "owner decision 2026-11-25" in section


def test_report_states_the_seed_and_that_it_differs_from_split_seed(results):
    text = render(results)
    assert "Training seed in `run_metadata.json`: 9; `split.seed` in the config: 42" in text
    assert "they **differ**" in text
    equal = render(results, split_seed=9)
    assert "are EQUAL (not allowed)" in equal


def test_report_flags_a_seed_key_in_the_config_and_a_hash_mismatch(results):
    text = render(results, config_dump={"split": {"seed": 42}, "training_seed": 9})
    assert "a training-seed key may be part of the hash" in text
    assert "DIFFERS from the recorded frozen hash" in render(results, recorded_hash="e" * 64)
    assert "equals the recorded frozen hash" in render(results)


def test_the_determinism_field_is_labelled_h_and_says_one_seed_gives_no_variance(results):
    text = render(results)
    assert "## 7. Determinism and expected variation [H]" in text
    assert "no estimate of run-to-run variance" in text
    assert br.HUMAN_ENTRY in text


def test_cap_sentence_flips_with_the_cost(results):
    assert "within cap" in render(results)  # 0.5 + 0.1 USD against 3 USD
    expensive = [synthetic_train(cost=3.2), synthetic_loadback(results[0]["run_id"])]
    assert "EXCEEDS the cap by $0.300" in render(expensive)


def test_load_back_section_applies_the_rule_both_ways(results):
    assert "the two losses are **equal**" in render(results)
    train = synthetic_train()
    differing = [train, synthetic_loadback(train["run_id"], saved=0.25, recomputed=0.2500001)]
    text = render(differing)
    assert "**NOT equal**" in text and "the owner sets a tolerance" in text


def test_loss_section_reports_the_rule_result(results):
    text = render(results)
    # losses 1.0, 0.96, ..., 0.24: window 2 -> median(1.0, 0.96) = 0.98, median(0.28, 0.24) = 0.26
    assert "median of first 2" in text and "median of last 2" in text
    assert "0.98" in text and "0.26" in text and "**decreased**" in text
    flat = synthetic_train(ok=False, losses=[0.5] * 20)
    assert "**did not decrease**" in render([flat])


def test_a_stopped_run_is_reported_and_has_no_checkpoint_row():
    text = render([synthetic_train(ok=False, losses=[0.5] * 20)])
    assert "**stopped / failed**" in text and "the loss did not decrease" in text
    assert "No successful run" in text and "model.pt" not in text


def test_a_run_without_a_load_back_says_so(results):
    text = render(results[:1])
    assert "load-back job has not been run" in text
    assert "was not read back" in text


def test_every_run_of_the_issue_is_in_the_spend_table():
    first = synthetic_train(stamp="20260101T000000Z", ok=False, losses=[0.5] * 20, cost=0.4)
    second = synthetic_train(stamp="20260102T000000Z", cost=0.5)
    text = render([first, second, synthetic_loadback(second["run_id"], cost=0.1)])
    assert first["run_id"] in text.split("## 5. Spend")[1]
    assert "3 job(s)" in text and "$1.0000 upper bound" in text


def test_ledger_row_has_issue_cap_spent_remaining_date_and_run_id(results):
    row = "\n".join(br.ledger_row_text(results))
    assert (
        "| #20 | $3.00 | $0.60 (upper bound, wall-clock; $0.54 in-container) | $2.40 | "
        f"2026-01-01 | {results[0]['run_id']} |"
    ) in row
    assert "2 launch(es)" in row


def test_main_writes_the_same_bytes_twice_and_prints_the_ledger_row(tmp_path, capfd, results):
    folder = tmp_path / "results"
    for record in results:
        suffix = ".loadback" if record["job"] == "loadback" else ""
        folder.mkdir(exist_ok=True)
        (folder / f"{record['run_id']}{suffix}.json").write_text(json.dumps(record), "utf-8")
    out = tmp_path / "report.md"
    assert br.main([str(folder), str(out)]) == 0
    first = out.read_bytes()
    printed = capfd.readouterr().out
    assert "Ledger row for #20" in printed
    assert br.main([str(folder), str(out)]) == 0
    assert out.read_bytes() == first


def test_main_usage_and_empty_directory(tmp_path, capsys):
    assert br.main([]) == 2
    assert br.main([str(tmp_path), str(tmp_path / "r.md")]) == 1
    assert "no result files" in capsys.readouterr().err


@pytest.mark.skipif(not REPORT.exists(), reason="the committed report is created by the run")
def test_committed_report_equals_a_fresh_regeneration():
    from project1.core.config import config_hash as hash_of

    config = load_config(ROOT / "configs" / "round0.yaml")
    recorded = (ROOT / "configs" / "round0.sha256").read_text(encoding="utf-8").strip()
    fresh = br.render_report(
        st.load_results(RESULTS_DIR),
        split_seed=config.split.seed,
        config_dump=config.model_dump(mode="json"),
        config_hash=hash_of(config),
        recorded_hash=recorded,
    )
    assert REPORT.read_bytes().decode("utf-8") == fresh
    assert "\r" not in fresh
    assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]", fresh)
