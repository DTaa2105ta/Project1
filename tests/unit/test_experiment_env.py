"""CPU tests of ``project1.experiment_env`` (P1_* overrides of the training job)."""

from __future__ import annotations

import pytest

from project1.ops.experiment_env import (
    MODAL_MAX_TIMEOUT_S,
    OverrideError,
    Overrides,
    check_resolution,
    read_overrides,
)


def test_no_variable_keeps_the_baseline():
    assert read_overrides({"PATH": "/usr/bin"}) == Overrides()
    assert not read_overrides({}).active


def test_empty_strings_count_as_unset():
    assert read_overrides({"P1_EXPERIMENT": "  ", "P1_STEPS": ""}) == Overrides()


def test_full_override_is_parsed_and_kept_for_the_image():
    env = {
        "P1_EXPERIMENT": "k1b",
        "P1_RESOLUTION": "644",
        "P1_BACKBONE": "dinov2reg_vit_base_14",
        "P1_STEPS": "10000",
        "P1_GPU": "H100",
        "P1_CAP_USD": "15",
        "P1_ALLOW_NO_ESTIMATE": "1",
        "HOME": "/root",
    }
    o = read_overrides(env)
    assert o.active and o.experiment == "k1b"
    assert (o.resolution, o.backbone, o.steps, o.gpu, o.cap_usd) == (
        644,
        "dinov2reg_vit_base_14",
        10000,
        "H100",
        15.0,
    )
    assert o.allow_no_estimate is True
    assert "HOME" not in o.env and o.env["P1_GPU"] == "H100"


@pytest.mark.parametrize(
    "env",
    [
        {"P1_STEPS": "300"},  # override without an experiment name
        {"P1_EXPERIMENT": "Baseline"},  # uppercase
        {"P1_EXPERIMENT": "baseline"},  # reserved
        {"P1_EXPERIMENT": "a" * 17},  # too long
        {"P1_EXPERIMENT": "k1", "P1_STEPS": "0"},
        {"P1_EXPERIMENT": "k1", "P1_STEPS": "1e4"},
        {"P1_EXPERIMENT": "k1", "P1_CAP_USD": "-1"},
        {"P1_EXPERIMENT": "k1", "P1_CAP_USD": "nan"},
        {"P1_EXPERIMENT": "k1", "P1_BACKBONE": "dinov2_vit_large_14"},
        {"P1_EXPERIMENT": "k1", "P1_ALLOW_NO_ESTIMATE": "yes"},
        {"P1_EXPERIMENT": "k1", "P1_TYPO": "1"},
    ],
)
def test_invalid_values_refuse(env):
    with pytest.raises(OverrideError):
        read_overrides(env)


def test_resolution_must_be_frozen():
    check_resolution(None, [392, 644, 1022])
    check_resolution(644, [392, 644, 1022])
    with pytest.raises(OverrideError):
        check_resolution(512, [392, 644, 1022])


def test_modal_timeout_limit_is_24_hours():
    assert MODAL_MAX_TIMEOUT_S == 24 * 3600


def test_k2b_flags_default_off_and_parse():
    base = read_overrides({"P1_EXPERIMENT": "k1b"})
    assert (base.crop, base.attn, base.arm) == (None, "eager", None)
    o = read_overrides(
        {"P1_EXPERIMENT": "k2ba2m", "P1_CROP": "518", "P1_ARM": "k2b:A2m", "P1_ATTN": "eager"}
    )
    assert (o.crop, o.attn, o.arm) == (518, "eager", "k2b:A2m")
    assert read_overrides({"P1_EXPERIMENT": "k2ba1m", "P1_ATTN": "sdpa"}).attn == "sdpa"


@pytest.mark.parametrize(
    "env",
    [
        {"P1_EXPERIMENT": "k2b", "P1_CROP": "500"},  # not a multiple of 14
        {"P1_EXPERIMENT": "k2b", "P1_CROP": "518", "P1_RESOLUTION": "644"},  # both sizes
        {"P1_EXPERIMENT": "k2b", "P1_ATTN": "flash"},
        {"P1_EXPERIMENT": "k2b", "P1_ARM": "A2m"},  # no kaizen prefix
        {"P1_CROP": "518"},  # no experiment name
    ],
)
def test_k2b_flags_refuse(env):
    with pytest.raises(OverrideError):
        read_overrides(env)
