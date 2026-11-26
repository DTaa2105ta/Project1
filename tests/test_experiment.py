"""Experiment files (Refs #23): validation, P1_* mapping, and the dry-run recipe vs train records.

CPU only; reads the committed configs, split.json and train records; launches nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from project1 import cli
from project1.ops.experiment import (
    Experiment,
    ExperimentError,
    compare_table,
    job_defaults,
    job_recipe,
    load_experiment,
    to_env,
)

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"
RUNS = {
    "r0_392_vits.yaml": "reports/baseline_392/results/baseline392-20261125T200809Z-l4-small.json",
    "r0_644_vits.yaml": "reports/experiments/r0s/results/r0s644-20261126T135424Z-l40s-small.json",
    "k1_644_vitb.yaml": "reports/experiments/k1b/results/k1b644-20261126T141828Z-h100-base.json",
}


@pytest.fixture(scope="module")
def defaults():
    return job_defaults(ROOT)


def _base(**kw):
    data = {
        "name": "baseline",
        "resolution": 392,
        "backbone": "dinov2reg_vit_small_14",
        "steps": 10000,
        "seed": 9,
        "gpu": "L4",
        "cap_usd": 3.0,
        "registration": "plan section 14",
    }
    data.update(kw)
    return Experiment.model_validate(data)


def test_job_defaults_are_the_20_baseline(defaults):
    assert defaults == {
        "resolution": 392,
        "backbone": "dinov2reg_vit_small_14",
        "steps": 10000,
        "gpu": "L4",
        "cap_usd": 3.0,
    }


def test_baseline_maps_to_no_variable(defaults):
    assert to_env(load_experiment(EXP / "r0_392_vits.yaml"), defaults) == {}


def test_baseline_name_with_other_values_is_refused(defaults):
    with pytest.raises(ExperimentError, match="differ from the job defaults"):
        to_env(_base(gpu="L40S"), defaults)


def test_only_differing_values_become_variables(defaults):
    env = to_env(_base(name="x1", resolution=644, cap_usd=6.0), defaults)
    assert env == {"P1_CAP_USD": "6", "P1_EXPERIMENT": "x1", "P1_RESOLUTION": "644"}


@pytest.mark.parametrize(
    "bad",
    [
        {"extra": 1},
        {"gpu": "B200"},
        {"backbone": "vit_l"},
        {"steps": 0},
        {"name": "Bad-Name"},
        {"registration": ""},
    ],
)
def test_invalid_files_are_refused(bad):
    with pytest.raises(ValidationError):
        _base(**bad)


@pytest.mark.parametrize("name", sorted(RUNS))
def test_recipe_matches_the_train_record_field_by_field(name):
    exp = load_experiment(EXP / name)
    record = json.loads((ROOT / RUNS[name]).read_text(encoding="utf-8"))
    recipe = job_recipe(exp, ROOT)
    table, ok = compare_table(recipe, record)
    assert ok, table
    assert recipe["env"] == (record["preflight"].get("experiment_overrides") or {})


def test_resolution_outside_the_frozen_config_is_refused():
    with pytest.raises(ExperimentError, match="preflight refuses"):
        job_recipe(_base(name="x2", resolution=500), ROOT)


def test_cli_train_without_dry_run_only_prints_the_command(capsys, monkeypatch):
    monkeypatch.setattr(cli, "REPO_ROOT", ROOT)
    assert cli.main(["train", "--exp", str(EXP / "k1_644_vitb.yaml")]) == 0
    out = capsys.readouterr().out
    assert "never launches" in out and "P1_EXPERIMENT=k1b" in out
