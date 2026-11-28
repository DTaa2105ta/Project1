"""Tests for the MLflow tracking wrapper (task #19). CPU only: no Modal, no GPU, no network.

Every expected value comes from its source: the frozen config (``load_config``, ``config_hash``),
``split.verify_file``, the cost helpers of ``smoke_test`` / ``volume_counts``, the constants of
``project1.tracking`` and the call arguments. Test-only fixtures (the commit hashes, the synthetic
split file, the fake clock) are marked as such. The real HSS-IAD data and the holdout are never
opened: the split file is synthetic.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from project1.core import split
from project1.core.config import Config, config_hash, load_config
from project1.ops import tracking
from project1.ops.cost import GPU_USD_PER_SECOND, cost_usd, estimate_cost, price_per_second

ROOT = Path(__file__).resolve().parents[2]
CONCURRENT_WRITERS = 4  # test fixture, [A] PM
COMMIT = "0123456789abcdef0123456789abcdef01234567"  # test-only fixture: 40 hex characters
SUBMODULE = "89abcdef0123456789abcdef0123456789abcdef"  # test-only fixture
CFG = load_config(ROOT / "configs" / "round0.yaml")
TRAIN_SEED = CFG.split.seed + 1  # a training seed that cannot be mistaken for split.seed
RESOLUTION = CFG.resolutions[0]
AT_METRIC = next(m for m in CFG.selection.metrics if "@" in m)  # a real metric name with "@"
AT_KEY = f"{tracking.POOLED_SCOPE}/{AT_METRIC.replace('@', tracking.AT_REPLACEMENT)}"


@pytest.fixture
def split_file(tmp_path):
    """A synthetic split file with a valid sha256 (no real image id)."""
    doc = {"format_version": 1, "images": []}
    doc["sha256"] = split.document_hash(doc)
    path = tmp_path / "split.json"
    path.write_text(split.render(doc), encoding="utf-8")
    return path


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "store"
    tracking.create_experiment(path)
    return path


def start(store, split_file, **over):
    """Arguments of ``track_run`` with test defaults."""
    args = {
        "tracking_path": store,
        "run_id": "run-a",
        "run_kind": "train",
        "config": CFG,
        "split_path": split_file,
        "seed": TRAIN_SEED,
        "resolution": RESOLUTION,
        "submodule_commit": SUBMODULE,
        "git_commit": COMMIT,
        "git_dirty": False,
    }
    args.update(over)
    return args


def read(store, mlflow_run_id):
    client, _ = tracking.open_store(store)
    return client, client.get_run(mlflow_run_id)


def all_runs(store):
    client, experiment_id = tracking.open_store(store)
    return client.search_runs([experiment_id], run_view_type=mlflow.entities.ViewType.ALL)


def log_one(store, split_file, **over):
    """Run an empty body; return the MLflow run id."""
    with tracking.track_run(**start(store, split_file, **over)) as run:
        return run.mlflow_run_id


# --- store and wrapper -----------------------------------------------------------------------


def test_create_experiment_is_idempotent(tmp_path):
    path = tmp_path / "new" / "store"
    first = tracking.create_experiment(path)
    assert tracking.create_experiment(path) == first
    client, _ = tracking.open_store(path)
    assert [e.name for e in client.search_experiments()] == [tracking.EXPERIMENT_NAME]


def test_missing_experiment_is_an_error_and_nothing_is_created(tmp_path, split_file):
    missing = tmp_path / "nowhere"
    with pytest.raises(tracking.ExperimentMissingError):
        log_one(missing, split_file)
    assert not missing.exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(tracking.ExperimentMissingError, match=tracking.EXPERIMENT_NAME):
        log_one(empty, split_file)
    with pytest.raises(tracking.ExperimentMissingError):
        tracking.find_run(empty, "run-a", "train", tracking.NO_AGGREGATION)


def test_tracking_path_has_no_default(store, split_file):
    args = start(store, split_file)
    del args["tracking_path"]
    with pytest.raises(TypeError, match="tracking_path"):
        tracking.track_run(**args)


def test_wrapper_sets_the_env_var_and_leaves_no_global_state(store, split_file, monkeypatch):
    monkeypatch.setenv(tracking.FILE_STORE_ENV, "unset-by-this-test")
    monkeypatch.delenv(tracking.FILE_STORE_ENV)
    uri_before = mlflow.get_tracking_uri()
    log_one(store, split_file)
    assert os.environ[tracking.FILE_STORE_ENV] == "true"
    assert mlflow.get_tracking_uri() == uri_before
    assert mlflow.active_run() is None
    source = Path(tracking.__file__).read_text(encoding="utf-8")
    for forbidden in ("start_run", "set_tracking_uri", "set_experiment", "autolog"):
        assert f"{forbidden}(" not in source


def test_concurrent_threads_lose_no_run(store, split_file):
    errors, ids = [], {}

    def write(i):
        try:
            ids[i] = log_one(store, split_file, run_id=f"thread-{i}")
        except BaseException as exc:  # reported below, from the main thread
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(i,)) for i in range(CONCURRENT_WRITERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert_one_experiment_and_one_complete_run_each(
        store, [f"thread-{i}" for i in range(CONCURRENT_WRITERS)]
    )


PROCESS_WRITER = """
import json, sys
from project1.ops import tracking
from project1.core.config import load_config
a = json.loads(sys.argv[1])
with tracking.track_run(
    tracking_path=a["store"], run_id=a["run_id"], run_kind="train",
    config=load_config(a["config"]), split_path=a["split"], seed=a["seed"],
    resolution=a["resolution"], submodule_commit=a["sha"], git_commit=a["sha"], git_dirty=False,
) as run:
    run.log_metric("m", 1.0)
"""


def test_concurrent_processes_lose_no_run(store, split_file):
    run_ids = [f"process-{i}" for i in range(CONCURRENT_WRITERS)]
    procs = []
    for run_id in run_ids:
        payload = {
            "store": str(store),
            "run_id": run_id,
            "config": str(ROOT / "configs" / "round0.yaml"),
            "split": str(split_file),
            "seed": TRAIN_SEED,
            "resolution": RESOLUTION,
            "sha": COMMIT,
        }
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", PROCESS_WRITER, json.dumps(payload)],
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    for proc in procs:
        _, stderr = proc.communicate(timeout=300)
        assert proc.returncode == 0, stderr
    assert_one_experiment_and_one_complete_run_each(store, run_ids)


def assert_one_experiment_and_one_complete_run_each(store, run_ids):
    client, experiment_id = tracking.open_store(store)
    named = [e for e in client.search_experiments() if e.name == tracking.EXPERIMENT_NAME]
    assert len(named) == 1
    runs = all_runs(store)
    assert sorted(r.data.tags[tracking.TAG_RUN_ID] for r in runs) == sorted(run_ids)
    assert all(tracking._is_complete(r) for r in runs)
    for run_id in run_ids:
        assert tracking.find_run(store, run_id, "train", tracking.NO_AGGREGATION) is not None


# --- run identity and no overwrite -----------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"run_id": "-starts-with-dash"},
        {"run_id": "has space"},
        {"run_id": ""},
        {"run_kind": "not-a-kind"},
        {"aggregation": "not-an-aggregation"},
    ],
)
def test_invalid_identity_raises_before_any_run_exists(store, split_file, bad):
    with pytest.raises(tracking.IncompleteRunError):
        log_one(store, split_file, **bad)
    assert all_runs(store) == []


def test_every_kind_and_every_config_aggregation_is_accepted(store, split_file):
    for kind in tracking.RUN_KINDS:
        log_one(store, split_file, run_kind=kind)
    for aggregation in CFG.aggregations:
        mlflow_run_id = log_one(store, split_file, run_kind="metrics", aggregation=aggregation)
        _, run = read(store, mlflow_run_id)
        assert run.data.tags[tracking.TAG_AGGREGATION] == aggregation
        assert run.data.tags[tracking.TAG_ATTEMPT] == str(tracking.FIRST_ATTEMPT)


def snapshot(store, mlflow_run_id):
    client, run = read(store, mlflow_run_id)
    return (
        run.info.status,
        run.info.end_time,
        dict(run.data.params),
        dict(run.data.metrics),
        dict(run.data.tags),
        sorted(a.path for a in client.list_artifacts(mlflow_run_id)),
    )


def test_same_slot_twice_keeps_both_runs_and_find_run_takes_the_latest(
    store, split_file, monkeypatch
):
    first = log_one(store, split_file)
    before = snapshot(store, first)

    writes = []
    for name in ("log_batch", "log_metric", "log_artifact", "set_tag", "set_terminated"):
        original = getattr(MlflowClient, name)

        def spy(self, run_id, *args, _original=original, _name=name, **kwargs):
            writes.append((_name, run_id))
            return _original(self, run_id, *args, **kwargs)

        monkeypatch.setattr(MlflowClient, name, spy)
    for name in ("delete_run", "restore_run", "delete_tag", "log_param"):
        monkeypatch.setattr(MlflowClient, name, lambda *a, _n=name, **k: pytest.fail(_n))
    second = log_one(store, split_file)
    monkeypatch.undo()

    assert first != second
    assert {run_id for _, run_id in writes} == {second}
    assert snapshot(store, first) == before
    assert len(all_runs(store)) == 2
    _, run = read(store, second)
    assert run.data.tags[tracking.TAG_ATTEMPT] == str(tracking.FIRST_ATTEMPT + 1)
    found = tracking.find_run(store, "run-a", "train", tracking.NO_AGGREGATION)
    assert found.info.run_id == second
    # another slot of the same run-id is not counted
    other = log_one(store, split_file, run_kind="inference")
    assert read(store, other)[1].data.tags[tracking.TAG_ATTEMPT] == str(tracking.FIRST_ATTEMPT)
    assert tracking.find_run(store, "run-a", "metrics", tracking.NO_AGGREGATION) is None


def test_run_id_is_the_run_name_and_a_tag(store, split_file):
    _, run = read(store, log_one(store, split_file))
    assert run.info.run_name == "run-a"
    assert run.data.tags[tracking.TAG_RUN_ID] == "run-a"
    assert run.data.tags[tracking.TAG_RUN_KIND] == "train"
    assert run.data.tags[tracking.TAG_AGGREGATION] == tracking.NO_AGGREGATION
    assert run.data.tags[tracking.TAG_SCHEMA] == str(tracking.SCHEMA_VERSION)


# --- recorded provenance ---------------------------------------------------------------------


def test_provenance_params_and_config_artifact(store, split_file, tmp_path):
    mlflow_run_id = log_one(store, split_file)
    client, run = read(store, mlflow_run_id)
    params = run.data.params
    assert set(tracking.REQUIRED_PARAMS) <= set(params)
    assert params["config_hash"] == config_hash(CFG)
    assert params["split_hash"] == split.verify_file(split_file)
    assert params["submodule_commit"] == SUBMODULE
    assert params["git_commit"] == COMMIT
    assert params["git_dirty"] == "false"
    assert params["seed"] == str(TRAIN_SEED)
    assert params["seed"] != str(CFG.split.seed)
    assert params["resolution"] == str(RESOLUTION)
    # the real selection.* and fpr_targets values of the passed config
    assert json.loads(params["fpr_targets"]) == CFG.fpr_targets
    assert json.loads(params["resolutions"]) == CFG.resolutions
    assert json.loads(params["aggregations"]) == CFG.aggregations
    assert json.loads(params["selection.metrics"]) == CFG.selection.metrics
    assert json.loads(params["selection.weights"]) == CFG.selection.weights
    assert params["selection.tie_handling"] == CFG.selection.tie_handling
    assert float(params["selection.close_gap"]) == CFG.selection.close_gap
    assert json.loads(params["selection.cost_tiebreak"]) == CFG.selection.cost_tiebreak
    assert params["split.seed"] == str(CFG.split.seed)

    artifact = Path(client.download_artifacts(mlflow_run_id, tracking.CONFIG_ARTIFACT))
    restored = Config.model_validate_json(artifact.read_text(encoding="utf-8"))
    assert config_hash(restored) == params["config_hash"]


def test_a_modified_split_file_is_refused_before_any_run(store, split_file):
    doc = json.loads(split_file.read_text(encoding="utf-8"))
    doc["images"] = ["tampered"]
    split_file.write_text(split.render(doc), encoding="utf-8")
    with pytest.raises(tracking.IncompleteRunError, match="split_path"):
        log_one(store, split_file)
    with pytest.raises(tracking.IncompleteRunError, match="split_path"):
        log_one(store, split_file.with_name("absent.json"))
    assert all_runs(store) == []


def test_extra_params_and_tags(store, split_file):
    mlflow_run_id = log_one(
        store,
        split_file,
        extra_params={"backbone": "vit-test", "steps": 12},
        extra_tags={"note": "x"},
    )
    _, run = read(store, mlflow_run_id)
    assert run.data.params["backbone"] == "vit-test"
    assert run.data.params["steps"] == "12"
    assert run.data.tags["note"] == "x"
    for name in ("seed", "config_hash", "selection.close_gap", "fpr_targets"):
        with pytest.raises(tracking.IncompleteRunError, match=name):
            log_one(store, split_file, extra_params={name: 1})
    for name in (tracking.TAG_RUN_ID, tracking.TAG_COMPLETE, tracking.TAG_FAILURE):
        with pytest.raises(tracking.IncompleteRunError, match=name):
            log_one(store, split_file, extra_tags={name: "x"})


# --- GPU fields and cost ---------------------------------------------------------------------


def fake_clock(monkeypatch, seconds):
    """``tracking.time.monotonic`` returns 0 on the first call and ``seconds`` on the second."""
    ticks = iter([0.0, seconds])
    monkeypatch.setattr(tracking, "time", SimpleNamespace(monotonic=lambda: next(ticks)))


def test_cpu_run_records_wall_time_and_exact_zero_gpu_cost(store, split_file, monkeypatch):
    wall = 12.5  # test-only fixture
    fake_clock(monkeypatch, wall)
    _, run = read(store, log_one(store, split_file, gpu_type=tracking.GPU_NONE))
    assert run.data.params["gpu_type"] == tracking.GPU_NONE
    assert float(run.data.params["price_usd_per_second"]) == 0.0
    assert run.data.metrics["wall_seconds"] == wall
    assert run.data.metrics["gpu_hours"] == 0.0
    assert run.data.metrics["cost_usd"] == 0.0


def test_gpu_run_uses_the_imported_cost_helpers(store, split_file, monkeypatch):
    gpu, wall = next(iter(GPU_USD_PER_SECOND)), 36.0  # first listed GPU; test-only wall time
    fake_clock(monkeypatch, wall)
    _, run = read(store, log_one(store, split_file, gpu_type=gpu))
    assert run.data.params["gpu_type"] == gpu
    assert float(run.data.params["price_usd_per_second"]) == price_per_second(gpu)
    assert run.data.metrics["wall_seconds"] == wall
    assert run.data.metrics["gpu_hours"] == estimate_cost(wall)["gpu_hours"]
    assert run.data.metrics["cost_usd"] == cost_usd(wall, gpu)


def test_unknown_gpu_raises_before_any_run(store, split_file):
    with pytest.raises(tracking.IncompleteRunError, match="gpu_type"):
        log_one(store, split_file, gpu_type="NOT-A-GPU")
    assert all_runs(store) == []


# --- no half-written run looks complete ------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"git_commit": None},
        {"git_dirty": None},
        {"submodule_commit": None},
        {"submodule_commit": "not-a-hash"},
        {"seed": None},
        {"seed": True},
        {"resolution": 1},
    ],
)
def test_missing_or_invalid_start_field_raises_before_any_run_exists(store, split_file, bad):
    log_one(store, split_file, run_id="existing")
    with pytest.raises(tracking.IncompleteRunError, match=next(iter(bad))):
        log_one(store, split_file, **bad)
    assert len(all_runs(store)) == 1


def test_exception_in_the_body_ends_the_run_failed_and_propagates(store, split_file):
    class Boom(Exception):
        pass

    mlflow_run_id = None
    with (
        pytest.raises(Boom, match="the body failed"),
        tracking.track_run(**start(store, split_file)) as run,
    ):
        mlflow_run_id = run.mlflow_run_id
        raise Boom("the body failed")
    _, failed = read(store, mlflow_run_id)
    assert failed.info.status == "FAILED"
    assert failed.data.tags[tracking.TAG_COMPLETE] == "false"
    assert "the body failed" in failed.data.tags[tracking.TAG_FAILURE]
    assert tracking.find_run(store, "run-a", "train", tracking.NO_AGGREGATION) is None


def test_failed_attempt_is_counted_but_find_run_skips_it(store, split_file):
    complete = log_one(store, split_file)
    with pytest.raises(RuntimeError), tracking.track_run(**start(store, split_file)):
        raise RuntimeError("second attempt fails")
    third = log_one(store, split_file)
    _, run = read(store, third)
    assert run.data.tags[tracking.TAG_ATTEMPT] == str(tracking.FIRST_ATTEMPT + 2)
    assert tracking.find_run(store, "run-a", "train", tracking.NO_AGGREGATION).info.run_id == third
    assert read(store, complete)[1].data.tags[tracking.TAG_COMPLETE] == "true"


def test_read_back_with_a_missing_field_ends_failed_and_names_the_field(
    store, split_file, monkeypatch
):
    real = tracking._required_params
    dropped = "git_commit"

    def without_one(**kwargs):
        params = real(**kwargs)
        del params[dropped]
        return params

    monkeypatch.setattr(tracking, "_required_params", without_one)
    with pytest.raises(tracking.IncompleteRunError, match=dropped):
        log_one(store, split_file)
    (run,) = all_runs(store)
    assert run.info.status == "FAILED"
    assert run.data.tags[tracking.TAG_COMPLETE] == "false"
    assert dropped in run.data.tags[tracking.TAG_FAILURE]
    assert tracking.find_run(store, "run-a", "train", tracking.NO_AGGREGATION) is None


def test_a_finished_run_without_the_complete_tag_is_not_complete(store, split_file):
    mlflow_run_id = log_one(store, split_file)
    client, _ = read(store, mlflow_run_id)
    client.set_tag(mlflow_run_id, tracking.TAG_COMPLETE, "false")
    assert tracking.find_run(store, "run-a", "train", tracking.NO_AGGREGATION) is None


# --- metrics ---------------------------------------------------------------------------------


def test_metric_key_rule():
    assert tracking.metric_key(AT_METRIC) == AT_KEY
    assert tracking.metric_key("I-AUROC", scope="Casting_class1") == "Casting_class1/I-AUROC"
    assert tracking.metric_key("x", suffix=tracking.CI_LOWER_SUFFIX).endswith(
        tracking.CI_LOWER_SUFFIX
    )
    with pytest.raises(ValueError):
        tracking.metric_key("")


def test_log_metric_with_and_without_bounds_with_at_sign_and_with_step(store, split_file):
    with tracking.track_run(**start(store, split_file)) as run:
        run.log_metric("I-AUROC", 0.9)
        run.log_metric(AT_METRIC, 0.5, lower=0.4, upper=0.6)
        for step in range(3):
            run.log_metric("loss", 1.0 / (step + 1), step=step)
        run.log_metric("I-AUROC", 0.8, scope="Casting_class1")
        with pytest.raises(MlflowException):
            run.log_metric("bad#name", 1.0)
        mlflow_run_id = run.mlflow_run_id
    client, finished = read(store, mlflow_run_id)
    metrics = finished.data.metrics
    key = AT_KEY
    assert metrics[f"{tracking.POOLED_SCOPE}/I-AUROC"] == 0.9
    assert f"{tracking.POOLED_SCOPE}/I-AUROC{tracking.CI_LOWER_SUFFIX}" not in metrics
    assert (metrics[key], metrics[key + tracking.CI_LOWER_SUFFIX]) == (0.5, 0.4)
    assert metrics[key + tracking.CI_UPPER_SUFFIX] == 0.6
    assert metrics["Casting_class1/I-AUROC"] == 0.8
    history = client.get_metric_history(mlflow_run_id, f"{tracking.POOLED_SCOPE}/loss")
    assert [(m.step, m.value) for m in sorted(history, key=lambda m: m.step)] == [
        (0, 1.0),
        (1, 0.5),
        (2, 1.0 / 3),
    ]


# --- a moved or downloaded store opens -------------------------------------------------------


def test_rebase_makes_a_copied_store_open(tmp_path, split_file):
    a, b = tmp_path / "a", tmp_path / "b"
    tracking.create_experiment(a)
    with tracking.track_run(**start(a, split_file)) as run:
        run.log_metric(AT_METRIC, 0.5, lower=0.4, upper=0.6)
        mlflow_run_id = run.mlflow_run_id
    shutil.copytree(a, b)
    shutil.rmtree(a)

    client, _ = tracking.open_store(b)  # the copy still points into the deleted directory
    with pytest.raises(Exception):  # noqa: B017 - MLflow raises a store-specific error
        client.download_artifacts(mlflow_run_id, tracking.CONFIG_ARTIFACT)

    assert tracking.rebase_store(b) > 0
    assert tracking.rebase_store(b) == 0  # idempotent
    client, _ = tracking.open_store(b)
    run = client.get_run(mlflow_run_id)
    assert run.data.params["config_hash"] == config_hash(CFG)
    key = AT_KEY
    assert [
        run.data.metrics[key + s] for s in ("", tracking.CI_LOWER_SUFFIX, tracking.CI_UPPER_SUFFIX)
    ] == [0.5, 0.4, 0.6]
    artifact = Path(client.download_artifacts(mlflow_run_id, tracking.CONFIG_ARTIFACT))
    assert artifact.read_bytes() == tracking.config_json(CFG).encode("utf-8")
    assert tracking.find_run(b, "run-a", "train", tracking.NO_AGGREGATION) is not None


def test_rebase_cli_and_missing_directory(tmp_path):
    store = tmp_path / "s"
    tracking.create_experiment(store)
    assert tracking.main(["rebase", str(store)]) == 0
    with pytest.raises(FileNotFoundError):
        tracking.rebase_store(tmp_path / "absent")


# --- the guide -------------------------------------------------------------------------------


def pinned_version():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    (pin,) = [d for d in deps if d.startswith("mlflow-skinny")]
    match = re.fullmatch(r"mlflow-skinny==(\S+)", pin)
    assert match, f"mlflow-skinny must be pinned with ==, got {pin!r}"
    return match.group(1)


def test_guide_ui_command_uses_the_pinned_version_and_the_local_host():
    guide = (ROOT / "docs" / "mlflow.md").read_text(encoding="utf-8")
    versions = set(re.findall(r"uvx --from mlflow==(\S+)", guide))
    assert versions == {pinned_version()}
    for kind in ("train", "inference", "metrics"):  # the kinds the project logs
        assert f"`{kind}`" in guide
    assert tracking.UI_HOST in guide
    assert f"--host {tracking.UI_HOST}" in guide
    assert f"--port {tracking.UI_PORT}" in guide
    assert tracking.FILE_STORE_ENV in guide
    assert tracking.MLFLOW_VOLUME in guide
    assert "modal volume get" in guide
    assert "python -m project1.ops.tracking rebase" in guide


def test_kaizen_resolution_needs_the_explicit_opt_in(store, split_file):
    """k2b A2m: 518 is refused by default, accepted (and tagged) only with the opt-in."""
    with pytest.raises(tracking.IncompleteRunError, match="resolution"):
        log_one(store, split_file, resolution=518)
    run_id = log_one(store, split_file, resolution=518, allow_kaizen_resolution=True)
    _, run = read(store, run_id)
    assert run.data.tags["kaizen_resolution"] == "true"
    assert run.data.params["resolution"] == "518"
    with pytest.raises(tracking.IncompleteRunError, match="multiple of 14"):
        log_one(store, split_file, resolution=500, allow_kaizen_resolution=True)
