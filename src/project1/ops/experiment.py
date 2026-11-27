"""Experiment files: one YAML per training run, mapped onto the job's ``P1_*`` overrides (Refs #23).

An experiment file (``configs/experiments/<name>.yaml``) names what one training run of
``modal_jobs/train.py`` uses. It does not replace the frozen config (``configs/round0.yaml``) and
it adds no new job parameter: :func:`to_env` turns it into the ``P1_*`` environment variables of
plan section 14 (2026-11-26, read by :mod:`project1.ops.experiment_env`), and the seed is the job's
``--seed`` argument.

* ``name: baseline`` is the #20 baseline: it maps to **no** ``P1_*`` variable, and every other
  value must equal the job's own default (read from the job, never typed here).
* Any other name becomes ``P1_EXPERIMENT`` (the run-id prefix); a value is written as a ``P1_*``
  variable only when it differs from the job's default, which is how the recorded runs were
  launched (their ``preflight.experiment_overrides``).
* ``allow_no_estimate`` (``P1_ALLOW_NO_ESTIMATE=1``) is an extra field: the recorded r0s/k1b runs
  set it, so the recipe must carry it to match their records.

:func:`job_recipe` is the dry run: it imports the job module with that environment (importing it
launches nothing) and calls the job's own ``preflight``, ``run_parameters`` and
``train_timeout_s``. Nothing here talks to Modal.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, field_validator

from project1.ops.cost import GPU_USD_PER_SECOND
from project1.ops.experiment_env import BACKBONES, NAME_PATTERN, PREFIX

BASELINE_NAME = "baseline"
JOB_FILE = Path("modal_jobs") / "train.py"


class ExperimentError(ValueError):
    """An experiment file is invalid or does not match the job's defaults."""


class Experiment(BaseModel):
    """One training run. ``registration`` points to the plan section 14 row that registered it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    resolution: PositiveInt
    backbone: Literal["dinov2reg_vit_small_14", "dinov2reg_vit_base_14"]
    steps: PositiveInt
    seed: int
    gpu: str
    cap_usd: PositiveFloat
    registration: str = Field(min_length=1)
    allow_no_estimate: bool = False
    # k2b flags (P1_CROP, P1_ATTN, P1_ARM); defaults = off, mapped to no variable
    crop: PositiveInt | None = None
    attn_impl: Literal["eager", "sdpa"] = "eager"
    arm: str | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if v != BASELINE_NAME and not NAME_PATTERN.match(v):
            pattern = NAME_PATTERN.pattern
            raise ValueError(f"name {v!r} must be {BASELINE_NAME!r} or match {pattern}")
        return v

    @field_validator("gpu")
    @classmethod
    def _gpu(cls, v: str) -> str:
        if v not in GPU_USD_PER_SECOND:
            raise ValueError(f"gpu {v!r} has no price; known: {sorted(GPU_USD_PER_SECOND)}")
        return v


assert set(Experiment.model_fields["backbone"].annotation.__args__) == BACKBONES


def load_experiment(path: str | os.PathLike[str]) -> Experiment:
    """Read and validate one experiment YAML file."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ExperimentError(f"{path}: expected a mapping")
    return Experiment.model_validate(data)


@contextmanager
def _p1_environ(env: Mapping[str, str]) -> Iterator[None]:
    """``os.environ`` with every ``P1_*`` variable removed, then ``env`` set; restored after."""
    saved = {k: v for k, v in os.environ.items() if k.startswith(PREFIX)}
    for k in saved:
        del os.environ[k]
    os.environ.update(env)
    try:
        yield
    finally:
        for k in [k for k in os.environ if k.startswith(PREFIX)]:
            del os.environ[k]
        os.environ.update(saved)


def load_job(repo_root: Path, env: Mapping[str, str]):
    """Import ``modal_jobs/train.py`` as a fresh module under ``env`` (no launch, no Modal call)."""
    path = Path(repo_root) / JOB_FILE
    name = f"_p1_train_job_{abs(hash(tuple(sorted(env.items()))))}"
    with _p1_environ(env):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(name, None)
    return module


def job_defaults(repo_root: Path) -> dict:
    """The job's values with no ``P1_*`` set (the #20 baseline), read from the job module."""
    job = load_job(repo_root, {})
    from project1.core.config import load_config
    from project1.ops.run_checks import smoke_resolution

    config = load_config(job.CONFIG_PATH)
    return {
        "resolution": smoke_resolution(config.resolutions),
        "backbone": job.BACKBONE,
        "steps": job.TRAIN_STEPS,
        "gpu": job.GPU,
        "cap_usd": job.ISSUE_CAP_USD,
    }


def _env_number(value: float) -> str:
    return f"{value:g}"


def to_env(exp: Experiment, defaults: Mapping[str, object]) -> dict[str, str]:
    """The ``P1_*`` variables that make the job run ``exp`` (``{}`` for the baseline)."""
    differing = {k: getattr(exp, k) for k in defaults if getattr(exp, k) != defaults[k]}
    if exp.name == BASELINE_NAME:
        if differing or exp.allow_no_estimate or exp.crop or exp.attn_impl != "eager" or exp.arm:
            raise ExperimentError(
                f"name {BASELINE_NAME!r} means no P1_* variable, but these values differ from "
                f"the job defaults: {differing or {'allow_no_estimate': True}}"
            )
        return {}
    env = {"P1_EXPERIMENT": exp.name}
    keys = {
        "resolution": "P1_RESOLUTION",
        "backbone": "P1_BACKBONE",
        "steps": "P1_STEPS",
        "gpu": "P1_GPU",
        "cap_usd": "P1_CAP_USD",
    }
    for field, value in differing.items():
        env[keys[field]] = _env_number(value) if field == "cap_usd" else str(value)
    if exp.allow_no_estimate:
        env["P1_ALLOW_NO_ESTIMATE"] = "1"
    if exp.crop is not None:
        env["P1_CROP"] = str(exp.crop)
        env.pop("P1_RESOLUTION", None)  # the crop side is the model input size
    if exp.attn_impl != "eager":
        env["P1_ATTN"] = exp.attn_impl
    if exp.arm is not None:
        env["P1_ARM"] = exp.arm
    return dict(sorted(env.items()))


def job_recipe(exp: Experiment, repo_root: Path) -> dict:
    """What the training job would run for ``exp``, computed by the job's own functions.

    Runs the job's ``preflight`` (frozen config hash, split hash, seed, resolution); raises
    ``ExperimentError`` when it refuses. Launches nothing.
    """
    env = to_env(exp, job_defaults(repo_root))
    job = load_job(repo_root, env)
    try:
        info, _ = job.preflight(job.CONFIG_PATH, job.HASH_PATH, job.SPLIT_PATH, exp.seed)
    except job.PreflightError as exc:
        raise ExperimentError(f"the job's preflight refuses: {exc}") from exc
    with _p1_environ(env):
        params = job.run_parameters(info["seed"], info["resolution"], info["split_seed"])
        timeout = job.train_timeout_s()
    # the job adds these three to the launch parameters from the same values (train_baseline)
    params.update(
        backbone=job.BACKBONE, config_hash=info["config_hash"], split_hash=info["split_hash"]
    )
    return {
        "env": env,
        "run_id_prefix": f"{job.RUN_ID_PREFIX}{info['resolution']}",
        "gpu": job.GPU,
        "backbone": job.BACKBONE,
        "timeout_seconds": timeout,
        "config_sha256": info["config_hash"],
        "split_hash": info["split_hash"],
        "experiment_overrides": info.get("experiment_overrides"),
        "results_dir": Path(job.RESULTS_DIR).relative_to(Path(repo_root).resolve()).as_posix(),
        "params": params,
    }


def record_fields(record: Mapping) -> dict:
    """The fields of a train record that a recipe states, in the shape of :func:`job_recipe`."""
    run_id = record["run_id"]
    return {
        "env": dict(record["preflight"].get("experiment_overrides") or {}),
        "run_id_prefix": run_id.split("-", 1)[0],
        "gpu": record["gpu"],
        "backbone": record["backbone"],
        "timeout_seconds": record["timeout_seconds"],
        "config_sha256": record["config_sha256"],
        "split_hash": record["split_hash"],
        "experiment_overrides": record["preflight"].get("experiment_overrides"),
        "params": {k: record["params"][k] for k in record["params"]},
    }


def flatten(recipe: Mapping, prefix: str = "") -> dict[str, object]:
    """``{"params.seed": 9, ...}``; dict values below ``params`` are flattened one level."""
    out: dict[str, object] = {}
    for key, value in recipe.items():
        if key == "params":
            out.update({f"params.{k}": v for k, v in value.items()})
        else:
            out[f"{prefix}{key}"] = value
    return out


# Record fields that a recipe cannot state: they exist only after a launch.
LAUNCH_ONLY = (
    "params.run_id",
    "params.git_commit",
    "params.git_dirty",
    "params.submodule_commit",
    "params.split_file_sha256",
)


def compare_table(recipe: Mapping, record: Mapping) -> tuple[str, bool]:
    """Markdown table ``field | recipe | record | match`` and whether every stated field matches.

    ``results_dir`` is only in the recipe; launch-only record fields (:data:`LAUNCH_ONLY`) are
    listed as such and not counted.
    """
    a, b = flatten(recipe), flatten(record_fields(record))
    rows = ["| field | recipe (dry run) | train record | match |", "|---|---|---|---|"]
    ok = True
    for key in sorted(set(a) | set(b)):
        if key in LAUNCH_ONLY:
            rows.append(f"| {key} | (set at launch) | `{b.get(key)}` | n/a |")
            continue
        if key not in b:
            rows.append(f"| {key} | `{a[key]}` | (not in record) | n/a |")
            continue
        same = key in a and a[key] == b[key]
        ok &= same
        rows.append(f"| {key} | `{a.get(key)}` | `{b[key]}` | {'yes' if same else 'NO'} |")
    return "\n".join(rows), ok
