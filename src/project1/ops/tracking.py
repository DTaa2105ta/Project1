"""MLflow tracking wrapper on a file store (task #19).

Every run of the project (training, inference, metrics, calibration) is logged through
:func:`track_run`. The store is an MLflow **file store**: a plain directory, here a directory on a
Modal Volume (``MLFLOW_VOLUME``) that ``modal volume get`` copies as plain files. No server, no
database, no global MLflow state: the wrapper talks to the directory through an ``MlflowClient``
bound to it, and never calls ``mlflow.start_run``.

Run identity
------------
``run_id`` is the id of the training run that produced the checkpoint (task #48). It is the MLflow
run name and the tag ``TAG_RUN_ID``. A later step on the same checkpoint logs its own MLflow run
with the same ``run_id`` and a ``run_kind`` from ``RUN_KINDS``. A run is told apart by its slot
``(run_id, run_kind, aggregation)``; ``aggregation`` is an entry of the config's ``aggregations``
or ``NO_AGGREGATION``. A new run of an existing slot never replaces the old one: it gets the tag
``TAG_ATTEMPT`` = (number of runs of the slot, any status) + ``FIRST_ATTEMPT``. Simultaneous
launches of the *same* slot are not supported (run ids carry a UTC stamp); different run ids can
write at the same time.

A run is **complete** iff its status is FINISHED and its tag ``TAG_COMPLETE`` is ``true``; that tag
is the last write before the run is ended. :func:`find_run` returns the complete run of a slot with
the highest attempt.

Metric keys: ``<scope>/<name>`` (:func:`metric_key`); ``@`` in a name becomes ``AT_REPLACEMENT``
because MLflow rejects it; the bounds of a confidence interval are the separate metrics
``<key>`` + ``CI_LOWER_SUFFIX`` and ``<key>`` + ``CI_UPPER_SUFFIX``.

A downloaded or moved store keeps the absolute artifact paths of the machine that wrote it;
:func:`rebase_store` (``python -m project1.tracking rebase <store_dir>``) rewrites them.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml
from mlflow import MlflowClient
from mlflow.entities import Param, ViewType
from mlflow.entities import Run as MlflowRun
from mlflow.utils.validation import MAX_TAG_VAL_LENGTH

from project1.core.config import Config, config_hash
from project1.core.split import verify_file
from project1.ops.cost import GPU_USD_PER_SECOND, cost_usd, estimate_cost, price_per_second

FILE_STORE_ENV = "MLFLOW_ALLOW_FILE_STORE"  # MLflow 3.x refuses a file store without it
EXPERIMENT_NAME = "project1"

MLFLOW_VOLUME = "project1-mlflow"
MLFLOW_MOUNT = "/mlflow"
RUNS_DIR = str(PurePosixPath(MLFLOW_MOUNT) / "runs")  # real runs (#20 onward)
CHECK_DIR = str(PurePosixPath(MLFLOW_MOUNT) / "check")  # the proof run of #19
LOCAL_ROOT = "mlruns"  # local copy of the Volume, ignored by git

KIND_CHECK = "check"
RUN_KINDS = ("train", "inference", "metrics", "calibration", KIND_CHECK)
NO_AGGREGATION = "none"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
FIRST_ATTEMPT = 1

TAG_RUN_ID = "run_id"
TAG_RUN_KIND = "run_kind"
TAG_AGGREGATION = "aggregation"
TAG_ATTEMPT = "attempt"
TAG_COMPLETE = "complete"
TAG_FAILURE = "failure_reason"
TAG_SCHEMA = "schema_version"
SCHEMA_VERSION = 1
REQUIRED_TAGS = (TAG_RUN_ID, TAG_RUN_KIND, TAG_AGGREGATION, TAG_ATTEMPT, TAG_SCHEMA)

REQUIRED_PARAMS = (
    "config_hash",
    "split_hash",
    "submodule_commit",
    "git_commit",
    "git_dirty",
    "seed",
    "resolution",
    "gpu_type",
    "price_usd_per_second",
)
REQUIRED_METRICS = ("wall_seconds", "gpu_hours", "cost_usd")
GPU_NONE = "none"
CONFIG_ARTIFACT = "config.json"
PARAM_SEP = "."

POOLED_SCOPE = "pooled"
AT_REPLACEMENT = "_at_"
CI_LOWER_SUFFIX = "_ci_lower"
CI_UPPER_SUFFIX = "_ci_upper"

UI_HOST = "127.0.0.1"
UI_PORT = 5000

_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")


class IncompleteRunError(ValueError):
    """A start field is missing or invalid, or a finished run lacks a required field."""


class ExperimentMissingError(RuntimeError):
    """The store or its experiment ``EXPERIMENT_NAME`` does not exist (see create_experiment)."""


def _client(tracking_path: str | os.PathLike[str]) -> MlflowClient:
    """A client bound to the directory ``tracking_path`` (no global MLflow state is touched)."""
    os.environ[FILE_STORE_ENV] = "true"
    return MlflowClient(tracking_uri=str(Path(tracking_path).resolve()))


def create_experiment(tracking_path: str | os.PathLike[str]) -> str:
    """One-time setup: create the store directory and the experiment; return its id.

    Idempotent: when the experiment exists its id is returned. Not safe against two processes
    creating the *first* experiment at the same moment: run it once, before any run is logged.
    """
    path = Path(tracking_path)
    path.mkdir(parents=True, exist_ok=True)
    client = _client(path)
    existing = client.get_experiment_by_name(EXPERIMENT_NAME)
    return existing.experiment_id if existing else client.create_experiment(EXPERIMENT_NAME)


def open_store(tracking_path: str | os.PathLike[str]) -> tuple[MlflowClient, str]:
    """``(client, experiment id)`` of an existing store (creates nothing)."""
    if not Path(tracking_path).is_dir():
        raise ExperimentMissingError(
            f"{tracking_path} is not a directory; run create_experiment(tracking_path) once first"
        )
    client = _client(tracking_path)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise ExperimentMissingError(
            f"{tracking_path} has no experiment {EXPERIMENT_NAME!r}; run create_experiment first"
        )
    return client, experiment.experiment_id


def metric_key(name: str, scope: str = POOLED_SCOPE, suffix: str = "") -> str:
    """The one place that builds a metric key: ``<scope>/<name with @ -> AT_REPLACEMENT><suffix>``.

    Any other character MLflow rejects makes MLflow raise when the metric is logged.
    """
    if not name or not scope:
        raise ValueError("metric name and scope must be non-empty")
    return f"{scope}/{name.replace('@', AT_REPLACEMENT)}{suffix}"


def config_json(config: Config) -> str:
    """The validated config as JSON text: the content of the artifact ``CONFIG_ARTIFACT``."""
    return json.dumps(config.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def _flatten(value: object, prefix: str = "") -> dict[str, str]:
    """Nested mapping to ``{"a.b": text}``; lists and scalars become compact JSON (str as is)."""
    if isinstance(value, Mapping):
        out: dict[str, str] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}{PARAM_SEP}{key}" if prefix else str(key)))
        return out
    text = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
    return {prefix: text}


def _required_params(
    *,
    config: Config,
    split_hash: str,
    submodule_commit: str,
    git_commit: str,
    git_dirty: bool,
    seed: int,
    resolution: int,
    gpu_type: str,
) -> dict[str, str]:
    price = 0.0 if gpu_type == GPU_NONE else price_per_second(gpu_type)
    values = {
        "config_hash": config_hash(config),
        "split_hash": split_hash,
        "submodule_commit": submodule_commit,
        "git_commit": git_commit,
        "git_dirty": json.dumps(git_dirty),
        "seed": str(seed),
        "resolution": str(resolution),
        "gpu_type": gpu_type,
        "price_usd_per_second": repr(price),
    }
    assert tuple(values) == REQUIRED_PARAMS
    return values


def _slot_runs(
    client: MlflowClient, experiment_id: str, run_id: str, run_kind: str, aggregation: str
) -> list[MlflowRun]:
    """Every run (any status) of the slot ``(run_id, run_kind, aggregation)``."""
    runs: list[MlflowRun] = []
    token = None
    while True:
        page = client.search_runs(
            [experiment_id],
            filter_string=f'tags.{TAG_RUN_ID} = "{run_id}"',
            run_view_type=ViewType.ALL,
            page_token=token,
        )
        runs += page
        token = page.token
        if not token:
            break
    return [
        r
        for r in runs
        if r.data.tags.get(TAG_RUN_KIND) == run_kind
        and r.data.tags.get(TAG_AGGREGATION) == aggregation
    ]


def _is_complete(run: MlflowRun) -> bool:
    return run.info.status == "FINISHED" and run.data.tags.get(TAG_COMPLETE) == "true"


def find_run(
    tracking_path: str | os.PathLike[str], run_id: str, run_kind: str, aggregation: str
) -> MlflowRun | None:
    """The complete run of the slot with the highest attempt, or ``None`` if there is none."""
    if not RUN_ID_PATTERN.match(run_id):
        raise IncompleteRunError(f"run_id {run_id!r} does not match {RUN_ID_PATTERN.pattern}")
    client, experiment_id = open_store(tracking_path)
    complete = [
        r
        for r in _slot_runs(client, experiment_id, run_id, run_kind, aggregation)
        if _is_complete(r)
    ]
    return max(
        complete,
        key=lambda r: (int(r.data.tags[TAG_ATTEMPT]), r.info.start_time),
        default=None,
    )


@dataclass
class TrackedRun:
    """What :func:`track_run` yields: the id of the MLflow run and the way to log metrics."""

    mlflow_run_id: str
    _client: MlflowClient

    def log_metric(
        self,
        name: str,
        value: float,
        step: int | None = None,
        lower: float | None = None,
        upper: float | None = None,
        scope: str = POOLED_SCOPE,
    ) -> None:
        """Log ``value`` under ``metric_key(name, scope)`` and the bounds as separate metrics."""
        key = metric_key(name, scope)
        self._client.log_metric(self.mlflow_run_id, key, value, step=step)
        for bound, suffix in ((lower, CI_LOWER_SUFFIX), (upper, CI_UPPER_SUFFIX)):
            if bound is not None:
                self._client.log_metric(self.mlflow_run_id, key + suffix, bound, step=step)


def _check_start(
    *,
    run_id: str,
    run_kind: str,
    aggregation: str,
    config: Config,
    seed: int,
    resolution: int,
    submodule_commit: str | None,
    git_commit: str | None,
    git_dirty: bool | None,
    gpu_type: str,
    extra_params: Mapping[str, object],
    extra_tags: Mapping[str, object],
    allow_kaizen_resolution: bool = False,
) -> None:
    """Raise ``IncompleteRunError`` naming the field when a start field is missing or invalid.

    ``allow_kaizen_resolution`` (k2b A2m, default False): the model input size may be outside the
    frozen ``resolutions`` (a kaizen change, k2b.md section 5), but must be a positive multiple of
    14; the run is then tagged ``kaizen_resolution=true``.
    """
    problems: list[str] = []
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.match(run_id):
        problems.append(f"run_id {run_id!r} does not match {RUN_ID_PATTERN.pattern}")
    if run_kind not in RUN_KINDS:
        problems.append(f"run_kind {run_kind!r} is not one of {RUN_KINDS}")
    if aggregation != NO_AGGREGATION and aggregation not in config.aggregations:
        problems.append(
            f"aggregation {aggregation!r} is not {NO_AGGREGATION!r} or in the config's "
            f"aggregations {config.aggregations}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        problems.append(f"seed {seed!r} is not an int (the training seed, not split.seed)")
    if allow_kaizen_resolution:
        if (
            isinstance(resolution, bool)
            or not isinstance(resolution, int)
            or resolution <= 0
            or resolution % 14
        ):
            problems.append(f"kaizen resolution {resolution!r} is not a positive multiple of 14")
    elif resolution not in config.resolutions:
        problems.append(f"resolution {resolution!r} is not in the config's {config.resolutions}")
    for name, sha in (("submodule_commit", submodule_commit), ("git_commit", git_commit)):
        if not isinstance(sha, str) or not _GIT_SHA.match(sha):
            problems.append(f"{name} {sha!r} is not a 40-character git commit hash")
    if not isinstance(git_dirty, bool):
        problems.append(f"git_dirty {git_dirty!r} is not a bool")
    if gpu_type != GPU_NONE and gpu_type not in GPU_USD_PER_SECOND:
        problems.append(
            f"gpu_type {gpu_type!r} is not {GPU_NONE!r} or in {list(GPU_USD_PER_SECOND)}"
        )
    taken = {
        *REQUIRED_PARAMS,
        *_flatten(config.model_dump(mode="json")),
    }
    problems += [
        f"extra_params key {k!r} collides with a required name" for k in extra_params if k in taken
    ]
    reserved = {TAG_COMPLETE, TAG_FAILURE, *REQUIRED_TAGS}
    problems += [
        f"extra_tags key {k!r} collides with a required name" for k in extra_tags if k in reserved
    ]
    if problems:
        raise IncompleteRunError("; ".join(problems))


def _fail(client: MlflowClient, mlflow_run_id: str, reason: str) -> None:
    """End the run as FAILED, marked not complete, with the reason."""
    client.set_tag(mlflow_run_id, TAG_COMPLETE, "false")
    client.set_tag(mlflow_run_id, TAG_FAILURE, reason[:MAX_TAG_VAL_LENGTH])
    client.set_terminated(mlflow_run_id, "FAILED")


def _missing_fields(client: MlflowClient, mlflow_run_id: str) -> list[str]:
    """Names of the required params, metrics and tags that the run lacks."""
    data = client.get_run(mlflow_run_id).data
    return (
        [n for n in REQUIRED_PARAMS if n not in data.params]
        + [n for n in REQUIRED_METRICS if n not in data.metrics]
        + [n for n in REQUIRED_TAGS if n not in data.tags]
    )


@contextlib.contextmanager
def track_run(
    *,
    tracking_path: str | os.PathLike[str],
    run_id: str,
    run_kind: str,
    config: Config,
    split_path: str | os.PathLike[str],
    seed: int,
    resolution: int,
    submodule_commit: str | None,
    git_commit: str | None,
    git_dirty: bool | None,
    gpu_type: str = GPU_NONE,
    aggregation: str = NO_AGGREGATION,
    extra_params: Mapping[str, object] | None = None,
    extra_tags: Mapping[str, object] | None = None,
    allow_kaizen_resolution: bool = False,
) -> Iterator[TrackedRun]:
    """Log one run into the file store at ``tracking_path``; see the module docstring.

    ``seed`` is the training seed of this run (never ``split.seed``). ``git_commit``,
    ``git_dirty`` and ``submodule_commit`` are computed on the launching machine and passed in.
    ``split_path`` is read with ``project1.split.verify_file``. ``gpu_type`` is ``GPU_NONE`` or a
    key of ``smoke_test.GPU_USD_PER_SECOND``; for ``GPU_NONE`` the GPU-cost fields are exactly 0.

    Raises ``IncompleteRunError`` before any MLflow run exists when a start field is missing or
    invalid, ``ExperimentMissingError`` when the store has no experiment. An exception in the body
    ends the run FAILED (tag ``complete`` = ``false``) and propagates. When the run read back
    lacks a required field it is ended FAILED and ``IncompleteRunError`` names the fields.
    """
    extra_params, extra_tags = dict(extra_params or {}), dict(extra_tags or {})
    if allow_kaizen_resolution:
        extra_tags.setdefault("kaizen_resolution", "true")
    _check_start(
        run_id=run_id,
        run_kind=run_kind,
        aggregation=aggregation,
        config=config,
        seed=seed,
        resolution=resolution,
        submodule_commit=submodule_commit,
        git_commit=git_commit,
        git_dirty=git_dirty,
        gpu_type=gpu_type,
        extra_params=extra_params,
        extra_tags=extra_tags,
        allow_kaizen_resolution=allow_kaizen_resolution,
    )
    try:
        split_hash = verify_file(Path(split_path))
    except (OSError, ValueError) as exc:
        raise IncompleteRunError(f"split_path {split_path}: {exc}") from exc
    client, experiment_id = open_store(tracking_path)

    attempt = len(_slot_runs(client, experiment_id, run_id, run_kind, aggregation)) + FIRST_ATTEMPT
    tags = {
        **{k: str(v) for k, v in extra_tags.items()},
        TAG_RUN_ID: run_id,
        TAG_RUN_KIND: run_kind,
        TAG_AGGREGATION: aggregation,
        TAG_ATTEMPT: str(attempt),
        TAG_SCHEMA: str(SCHEMA_VERSION),
    }
    mlflow_run_id = client.create_run(experiment_id, tags=tags, run_name=run_id).info.run_id
    started = time.monotonic()
    try:
        params = _required_params(
            config=config,
            split_hash=split_hash,
            submodule_commit=submodule_commit,
            git_commit=git_commit,
            git_dirty=git_dirty,
            seed=seed,
            resolution=resolution,
            gpu_type=gpu_type,
        )
        params.update(_flatten(config.model_dump(mode="json")))
        params.update({k: str(v) for k, v in extra_params.items()})
        client.log_batch(mlflow_run_id, params=[Param(k, v) for k, v in params.items()])
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / CONFIG_ARTIFACT
            artifact.write_bytes(config_json(config).encode("utf-8"))
            client.log_artifact(mlflow_run_id, str(artifact))

        yield TrackedRun(mlflow_run_id, client)

        wall = time.monotonic() - started
        cost = 0.0 if gpu_type == GPU_NONE else cost_usd(wall, gpu_type)
        gpu_hours = 0.0 if gpu_type == GPU_NONE else estimate_cost(wall)["gpu_hours"]
        for name, value in zip(REQUIRED_METRICS, (wall, gpu_hours, cost), strict=True):
            client.log_metric(mlflow_run_id, name, value)
        missing = _missing_fields(client, mlflow_run_id)
        if missing:
            raise IncompleteRunError(f"run {mlflow_run_id} lacks required fields: {missing}")
        client.set_tag(mlflow_run_id, TAG_COMPLETE, "true")  # last write
        client.set_terminated(mlflow_run_id, "FINISHED")
    except BaseException as exc:
        _fail(client, mlflow_run_id, f"{type(exc).__name__}: {exc}")
        raise


def _rewrite_key(meta: Path, key: str, value: str) -> bool:
    """Set ``key`` of a ``meta.yaml`` to ``value`` if it has that key and another value."""
    data = yaml.safe_load(meta.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or key not in data or data[key] == value:
        return False
    data[key] = value
    temp = meta.with_name(meta.name + ".tmp")
    temp.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8", newline="\n")
    os.replace(temp, meta)
    return True


def rebase_store(store_dir: str | os.PathLike[str]) -> int:
    """Point the artifact paths of a copied file store inside ``store_dir``; return files changed.

    Rewrites ``artifact_location`` in every experiment ``meta.yaml`` and ``artifact_uri`` in every
    run ``meta.yaml`` under ``store_dir``. Idempotent (a second call changes 0 files); only the
    given directory is edited.
    """
    root = Path(store_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{store_dir} is not a directory")
    changed = 0
    for experiment_meta in sorted(root.glob("*/meta.yaml")):
        experiment_dir = experiment_meta.parent
        changed += _rewrite_key(experiment_meta, "artifact_location", str(experiment_dir))
        for run_meta in sorted(experiment_dir.glob("*/meta.yaml")):
            changed += _rewrite_key(run_meta, "artifact_uri", str(run_meta.parent / "artifacts"))
    return changed


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m project1.tracking rebase <store_dir>``."""
    parser = argparse.ArgumentParser(prog="python -m project1.tracking")
    sub = parser.add_subparsers(dest="command", required=True)
    rebase = sub.add_parser("rebase", help="point a copied file store's artifact paths inside it")
    rebase.add_argument("store_dir", type=Path)
    args = parser.parse_args(argv)
    print(f"rebased {rebase_store(args.store_dir)} file(s) in {args.store_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
