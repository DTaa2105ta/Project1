"""Tests for project1.config: loading, validation errors and hash stability."""

import copy
import math
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from project1.core.config import Config, config_hash, load_config

EXAMPLE = Path(__file__).parent / "fixtures" / "config_example.yaml"
# Pinned: sha256 of the canonical JSON of the example. Changing the schema defaults or the
# normalization rule changes this on purpose; update it only with a documented reason.
EXAMPLE_HASH = "fe2b1e76505ff71b118fee246040cb3b6ff95cb4870cd5d3b43e1b5eed994529"

DELETE = object()
NAN = float("nan")
INF = float("inf")


def example_dict() -> dict[str, Any]:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def write(tmp_path: Path, data: dict[str, Any] | str, name: str = "cfg.yaml") -> Path:
    path = tmp_path / name
    text = data if isinstance(data, str) else yaml.safe_dump(data)
    path.write_bytes(text.encode("utf-8"))
    return path


def apply(data: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    """Copy of ``data`` with the dotted path set to ``value`` (``DELETE`` removes the key)."""
    data = copy.deepcopy(data)
    *parents, last = dotted.split(".")
    node = data
    for key in parents:
        node = node[key]
    if value is DELETE:
        del node[last]
    else:
        node[last] = value
    return data


def mutated(path: str, value: Any) -> dict[str, Any]:
    return apply(example_dict(), path, value)


def error_locations(excinfo: pytest.ExceptionInfo[ValidationError]) -> list[tuple[Any, ...]]:
    return [tuple(err["loc"]) for err in excinfo.value.errors()]


# --- loading ---------------------------------------------------------------------------------


def test_example_loads_and_reads_back() -> None:
    cfg = load_config(EXAMPLE)
    assert cfg.resolutions == [392, 644, 1022]
    assert cfg.aggregations == ["top_1pct", "top_0.1pct", "max"]
    assert cfg.fpr_targets == [0.05]
    assert cfg.split.ratio.dev == 0.6
    assert cfg.split.ratio.holdout == 0.4
    assert cfg.split.seed == 42
    assert cfg.selection.metrics == ["I-AUROC", "AU-PRO@0.05", "AU-PRO@0.30", "FNR@FPR"]
    assert cfg.selection.weights == [1.0, 1.0, 1.0, 1.0]
    assert cfg.selection.tie_handling == "average_rank"
    assert cfg.selection.close_gap == 0.5
    assert cfg.selection.cost_tiebreak == ["latency", "vram"]
    assert cfg.selection.close_set_rule == "within_gap_of_best"
    assert cfg.selection.final_tiebreak == ["mean_rank", "aggregation_order"]
    assert cfg.recall_by_size.pixel_fpr_targets == [0.05, 0.01]


@pytest.mark.parametrize(
    "text",
    [
        "resolutions: [392]\nresolutions: [644]\n",
        "split:\n  seed: 1\n  seed: 2\n",  # nested duplicate
    ],
)
def test_duplicate_yaml_keys_are_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("content", ["", "- a\n- b\n"])
def test_non_mapping_file_is_rejected(tmp_path: Path, content: str) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, content))


# --- invalid inputs: the error location must be exactly the offending field -------------------
# Each case: (label, {dotted path: value}, expected error location prefix).

RBS = "recall_by_size"
PIXEL = "pixel_fpr_targets"

INVALID = [
    # unknown / extra keys
    ("extra top-level key", {"bogus": 1}, ("bogus",)),
    ("extra nested key", {"selection.bogus": 1}, ("selection", "bogus")),
    ("extra key in ratio", {"split.ratio.bogus": 1}, ("split", "ratio", "bogus")),
    ("training seed is not frozen config", {"training_seed": 1}, ("training_seed",)),
    # missing required keys
    ("missing resolutions", {"resolutions": DELETE}, ("resolutions",)),
    ("missing aggregations", {"aggregations": DELETE}, ("aggregations",)),
    ("missing split", {"split": DELETE}, ("split",)),
    ("missing split ratio", {"split.ratio": DELETE}, ("split", "ratio")),
    ("missing ratio.dev", {"split.ratio.dev": DELETE}, ("split", "ratio", "dev")),
    ("missing ratio.holdout", {"split.ratio.holdout": DELETE}, ("split", "ratio", "holdout")),
    # wrong types
    ("seed not a number", {"split.seed": "abc"}, ("split", "seed")),
    ("seed numeric string", {"split.seed": "42"}, ("split", "seed")),
    ("seed bool", {"split.seed": True}, ("split", "seed")),
    ("seed float", {"split.seed": 42.5}, ("split", "seed")),
    ("resolution float", {"resolutions": [392.0]}, ("resolutions", 0)),
    ("resolutions not a list", {"resolutions": 392}, ("resolutions",)),
    ("fpr_targets string", {"fpr_targets": ["0.05"]}, ("fpr_targets", 0)),
    ("fpr_targets bool", {"fpr_targets": [True]}, ("fpr_targets", 0)),
    ("close_gap string", {"selection.close_gap": "0.5"}, ("selection", "close_gap")),
    ("weights string", {"selection.weights": [1, 1, 1, "1"]}, ("selection", "weights", 3)),
    # empty lists
    ("empty resolutions", {"resolutions": []}, ("resolutions",)),
    ("empty aggregations", {"aggregations": []}, ("aggregations",)),
    ("empty fpr_targets", {"fpr_targets": []}, ("fpr_targets",)),
    ("empty pixel_fpr_targets", {f"{RBS}.{PIXEL}": []}, (RBS, PIXEL)),
    ("empty metrics", {"selection.metrics": []}, ("selection", "metrics")),
    ("empty cost_tiebreak", {"selection.cost_tiebreak": []}, ("selection", "cost_tiebreak")),
    ("empty final_tiebreak", {"selection.final_tiebreak": []}, ("selection", "final_tiebreak")),
    # value ranges
    ("non-positive resolution", {"resolutions": [0]}, ("resolutions", 0)),
    ("negative resolution", {"resolutions": [-392]}, ("resolutions", 0)),
    ("blank aggregation", {"aggregations": ["max", " "]}, ("aggregations", 1)),
    ("fpr_targets zero", {"fpr_targets": [0.0]}, ("fpr_targets", 0)),
    ("fpr_targets negative", {"fpr_targets": [-0.05]}, ("fpr_targets", 0)),
    ("fpr_targets above 1", {"fpr_targets": [1.5]}, ("fpr_targets", 0)),
    ("pixel_fpr_targets 0", {f"{RBS}.{PIXEL}": [0.0]}, (RBS, PIXEL, 0)),
    ("pixel_fpr_targets 1", {f"{RBS}.{PIXEL}": [1.0]}, (RBS, PIXEL, 0)),
    ("pixel_fpr_targets negative", {f"{RBS}.{PIXEL}": [0.05, -0.1]}, (RBS, PIXEL, 1)),
    ("pixel_fpr_targets above 1", {f"{RBS}.{PIXEL}": [1.2]}, (RBS, PIXEL, 0)),
    ("close_gap negative", {"selection.close_gap": -0.1}, ("selection", "close_gap")),
    ("weights too short", {"selection.weights": [1, 1, 1]}, ("selection", "weights")),
    ("weights too long", {"selection.weights": [1, 1, 1, 1, 1]}, ("selection", "weights")),
    ("weight zero", {"selection.weights": [1, 1, 1, 0]}, ("selection", "weights", 3)),
    ("weight negative", {"selection.weights": [1, 1, 1, -1]}, ("selection", "weights", 3)),
    # split ratio
    (
        "ratio holdout zero",
        {"split.ratio": {"dev": 1.0, "holdout": 0.0}},
        ("split", "ratio", "holdout"),
    ),
    (
        "ratio negative part",
        {"split.ratio": {"dev": 1.4, "holdout": -0.4}},
        ("split", "ratio", "holdout"),
    ),
    ("ratio dev zero", {"split.ratio": {"dev": 0.0, "holdout": 1.0}}, ("split", "ratio", "dev")),
    ("ratio sum above 1", {"split.ratio": {"dev": 0.6, "holdout": 0.5}}, ("split", "ratio")),
    ("ratio sum below 1", {"split.ratio": {"dev": 0.5, "holdout": 0.4}}, ("split", "ratio")),
    (
        "ratio sum off by 1e-6",
        {"split.ratio": {"dev": 0.6, "holdout": 0.400001}},
        ("split", "ratio"),
    ),
    # unsupported enum values
    (
        "bad close_set_rule",
        {"selection.close_set_rule": "chained"},
        ("selection", "close_set_rule"),
    ),
    (
        "bad final_tiebreak entry",
        {"selection.final_tiebreak": ["mean_rank", "x"]},
        ("selection", "final_tiebreak", 1),
    ),
    ("bad tie_handling", {"selection.tie_handling": "min_rank"}, ("selection", "tie_handling")),
    (
        "bad cost_tiebreak",
        {"selection.cost_tiebreak": ["latency", "price"]},
        ("selection", "cost_tiebreak", 1),
    ),
    ("unknown metric", {"selection.metrics": ["I-AUROC", "P-AP"]}, ("selection", "metrics", 1)),
    # duplicates in every list whose entries must be distinct
    ("duplicate resolutions", {"resolutions": [392, 392]}, ("resolutions",)),
    ("duplicate aggregations", {"aggregations": ["max", "max"]}, ("aggregations",)),
    ("duplicate aggregations after strip", {"aggregations": ["max", " max"]}, ("aggregations",)),
    (
        "duplicate aggregations after strip 2",
        {"aggregations": ["max ", "\tmax\n"]},
        ("aggregations",),
    ),
    ("duplicate fpr_targets", {"fpr_targets": [0.05, 0.05]}, ("fpr_targets",)),
    ("duplicate fpr_targets int/float", {"fpr_targets": [1, 1.0]}, ("fpr_targets",)),
    ("duplicate pixel_fpr_targets", {f"{RBS}.{PIXEL}": [0.05, 0.05]}, (RBS, PIXEL)),
    ("duplicate metrics", {"selection.metrics": ["I-AUROC", "I-AUROC"]}, ("selection", "metrics")),
    (
        "duplicate cost_tiebreak",
        {"selection.cost_tiebreak": ["vram", "vram"]},
        ("selection", "cost_tiebreak"),
    ),
    (
        "duplicate final_tiebreak",
        {"selection.final_tiebreak": ["mean_rank"] * 2},
        ("selection", "final_tiebreak"),
    ),
    # NaN and infinity in every numeric field
    ("close_gap nan", {"selection.close_gap": NAN}, ("selection", "close_gap")),
    ("close_gap inf", {"selection.close_gap": INF}, ("selection", "close_gap")),
    ("close_gap -inf", {"selection.close_gap": -INF}, ("selection", "close_gap")),
    ("weights nan", {"selection.weights": [1, 1, 1, NAN]}, ("selection", "weights", 3)),
    ("weights inf", {"selection.weights": [1, 1, 1, INF]}, ("selection", "weights", 3)),
    ("fpr_targets nan", {"fpr_targets": [NAN]}, ("fpr_targets", 0)),
    ("fpr_targets inf", {"fpr_targets": [INF]}, ("fpr_targets", 0)),
    ("pixel_fpr_targets nan", {f"{RBS}.{PIXEL}": [NAN]}, (RBS, PIXEL, 0)),
    ("pixel_fpr_targets inf", {f"{RBS}.{PIXEL}": [INF]}, (RBS, PIXEL, 0)),
    ("ratio dev nan", {"split.ratio.dev": NAN}, ("split", "ratio", "dev")),
    ("ratio holdout inf", {"split.ratio.holdout": INF}, ("split", "ratio", "holdout")),
]


@pytest.mark.parametrize(("label", "changes", "expected"), INVALID, ids=[c[0] for c in INVALID])
def test_invalid_config_is_rejected_naming_the_field(
    tmp_path: Path, label: str, changes: dict[str, Any], expected: tuple[Any, ...]
) -> None:
    data = example_dict()
    for dotted, value in changes.items():
        data = apply(data, dotted, value)
    with pytest.raises(ValidationError) as excinfo:
        load_config(write(tmp_path, data))
    locations = error_locations(excinfo)
    assert any(loc[: len(expected)] == expected for loc in locations), (
        f"{label}: expected an error at {expected}, got {locations}"
    )


def test_nan_and_inf_reach_the_loader_as_non_finite_floats(tmp_path: Path) -> None:
    """Guards the NaN/inf cases above: they must really be written as .nan / .inf in YAML."""
    text = write(tmp_path, mutated("selection.close_gap", NAN)).read_text(encoding="utf-8")
    assert ".nan" in text
    assert math.isnan(yaml.safe_load(text)["selection"]["close_gap"])
    text = write(tmp_path, mutated("fpr_targets", [INF])).read_text(encoding="utf-8")
    assert ".inf" in text


def test_yaml_scientific_notation_without_dot_is_rejected_as_a_string(tmp_path: Path) -> None:
    """PyYAML (YAML 1.1) reads ``1e-2`` as a string: write 0.01. The schema must not accept it."""
    text = EXAMPLE.read_text(encoding="utf-8").replace("fpr_targets: [0.05]", "fpr_targets: [1e-2]")
    assert yaml.safe_load(text)["fpr_targets"] == ["1e-2"]
    with pytest.raises(ValidationError) as excinfo:
        load_config(write(tmp_path, text))
    assert error_locations(excinfo) == [("fpr_targets", 0)]


def test_equal_weights_are_allowed() -> None:
    """Duplicates are rejected in set-like lists, but equal weights are the documented default."""
    assert Config.model_validate(example_dict()).selection.weights == [1.0] * 4


# --- split ratio: tolerance comparison --------------------------------------------------------


@pytest.mark.parametrize(
    ("dev", "holdout"),
    [
        (0.6, 0.4),
        (0.1, 0.9),
        (0.7, 0.3),
        (0.3, 0.7),
        (0.5, 0.5),
        (0.6, 0.4 + 1e-12),  # float noise well inside the 1e-9 tolerance
        (0.6 - 1e-12, 0.4),
    ],
)
def test_split_ratio_accepts_parts_that_sum_to_one(dev: float, holdout: float) -> None:
    ratio = Config.model_validate(
        mutated("split.ratio", {"dev": dev, "holdout": holdout})
    ).split.ratio
    assert (ratio.dev, ratio.holdout) == (dev, holdout)


@pytest.mark.parametrize(
    ("dev", "holdout"),
    [(0.6, 0.5), (0.5, 0.4), (0.7, 0.4), (0.1, 0.8), (0.6, 0.4 + 1e-6), (0.6, 0.4 - 1e-6)],
)
def test_split_ratio_rejects_parts_that_do_not_sum_to_one(dev: float, holdout: float) -> None:
    with pytest.raises(ValidationError) as excinfo:
        Config.model_validate(mutated("split.ratio", {"dev": dev, "holdout": holdout}))
    assert error_locations(excinfo) == [("split", "ratio")]


def test_weights_length_error_is_located_at_weights(tmp_path: Path) -> None:
    with pytest.raises(ValidationError) as excinfo:
        load_config(write(tmp_path, mutated("selection.weights", [1, 1])))
    assert error_locations(excinfo) == [("selection", "weights")]


# --- defaults ---------------------------------------------------------------------------------


def test_minimal_config_gets_documented_defaults(tmp_path: Path) -> None:
    minimal = {
        "resolutions": [392],
        "aggregations": ["max"],
        "split": {"ratio": {"dev": 0.6, "holdout": 0.4}},
    }
    cfg = load_config(write(tmp_path, minimal))
    assert cfg.fpr_targets == [0.05]
    assert cfg.split.seed == 42
    assert cfg.recall_by_size.pixel_fpr_targets == [0.05, 0.01]
    assert cfg.selection.close_gap == 0.5
    assert cfg.selection.weights == [1.0] * 4
    assert cfg.selection.final_tiebreak == ["mean_rank", "aggregation_order"]


def test_default_weights_follow_metric_count(tmp_path: Path) -> None:
    data = mutated("selection.weights", DELETE)
    data["selection"]["metrics"] = ["I-AUROC", "FNR@FPR"]
    assert load_config(write(tmp_path, data)).selection.weights == [1.0, 1.0]


# --- hash -------------------------------------------------------------------------------------


def test_hash_is_64_lowercase_hex() -> None:
    assert re.fullmatch(r"[0-9a-f]{64}", config_hash(load_config(EXAMPLE)))


def test_hash_is_pinned_for_the_example() -> None:
    assert config_hash(load_config(EXAMPLE)) == EXAMPLE_HASH


def test_hash_ignores_key_order_whitespace_and_comments(tmp_path: Path) -> None:
    reference = config_hash(load_config(EXAMPLE))
    reordered = (
        "# a comment\n"
        "recall_by_size: {pixel_fpr_targets: [0.05,   0.01]}   # trailing\n"
        "selection:\n"
        "  final_tiebreak: [mean_rank, aggregation_order]\n"
        "  close_gap:   0.50\n"
        "  weights: [1.0, 1.0, 1.0, 1.0]\n"
        "  metrics: [I-AUROC, AU-PRO@0.05, AU-PRO@0.30, FNR@FPR]\n"
        "  cost_tiebreak: [latency, vram]\n"
        "  close_set_rule: within_gap_of_best\n"
        "  tie_handling: average_rank\n"
        "split: {seed: 42, ratio: {holdout: 0.4, dev: 0.6}}\n"
        "fpr_targets:\n  - 0.05\n"
        "aggregations: [top_1pct, top_0.1pct, max]\n"
        "resolutions: [392, 644, 1022]\n"
    )
    assert config_hash(load_config(write(tmp_path, reordered))) == reference


def test_hash_ignores_omitted_keys_equal_to_default(tmp_path: Path) -> None:
    reference = config_hash(load_config(EXAMPLE))
    data = example_dict()
    del data["fpr_targets"]
    del data["selection"]
    del data["recall_by_size"]
    del data["split"]["seed"]
    assert config_hash(load_config(write(tmp_path, data))) == reference


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("selection.close_gap", 0.6),
        ("resolutions", [392, 644, 1024]),
        ("resolutions", [644, 392, 1022]),  # list order is meaningful
        ("aggregations", ["top_0.1pct", "top_1pct", "max"]),  # order drives final tiebreak
        ("fpr_targets", [0.10]),
        ("split.seed", 43),
        ("split.ratio", {"dev": 0.7, "holdout": 0.3}),
        ("selection.weights", [1, 1, 1, 2]),
        ("selection.cost_tiebreak", ["vram", "latency"]),
        ("selection.final_tiebreak", ["aggregation_order", "mean_rank"]),
        ("recall_by_size.pixel_fpr_targets", [0.01, 0.05]),
    ],
)
def test_changing_any_value_changes_the_hash(tmp_path: Path, path: str, value: Any) -> None:
    reference = config_hash(load_config(EXAMPLE))
    changed = load_config(write(tmp_path, mutated(path, value)))
    assert config_hash(changed) != reference


def test_hash_treats_int_and_float_weights_alike(tmp_path: Path) -> None:
    """weights [1, 1, 1, 1] and [1.0, 1.0, 1.0, 1.0] are the same validated value."""
    as_int = load_config(write(tmp_path, mutated("selection.weights", [1, 1, 1, 1]), "a.yaml"))
    as_float = load_config(
        write(tmp_path, mutated("selection.weights", [1.0, 1.0, 1.0, 1.0]), "b.yaml")
    )
    assert config_hash(as_int) == config_hash(as_float) == EXAMPLE_HASH
    # Same check on a 2-metric config, where [1, 1] vs [1.0, 1.0] is the literal case.
    two = {"selection.metrics": ["I-AUROC", "FNR@FPR"]}
    base = apply(example_dict(), "selection.metrics", two["selection.metrics"])
    h_int = config_hash(Config.model_validate(apply(base, "selection.weights", [1, 1])))
    h_float = config_hash(Config.model_validate(apply(base, "selection.weights", [1.0, 1.0])))
    assert h_int == h_float


def test_aggregation_names_are_stripped() -> None:
    cfg = Config.model_validate(mutated("aggregations", [" top_1pct", "max "]))
    assert cfg.aggregations == ["top_1pct", "max"]
    assert config_hash(cfg) == config_hash(
        Config.model_validate(mutated("aggregations", ["top_1pct", "max"]))
    )


def test_negative_zero_close_gap_hashes_like_zero(tmp_path: Path) -> None:
    pos = load_config(write(tmp_path, mutated("selection.close_gap", 0), "a.yaml"))
    zero = load_config(write(tmp_path, mutated("selection.close_gap", 0.0), "b.yaml"))
    neg = load_config(write(tmp_path, mutated("selection.close_gap", -0.0), "c.yaml"))
    assert math.copysign(1.0, neg.selection.close_gap) == 1.0
    assert config_hash(pos) == config_hash(zero) == config_hash(neg)
    assert config_hash(neg) != EXAMPLE_HASH  # 0 differs from the example's 0.5


def test_reversing_aggregations_changes_the_hash() -> None:
    data = example_dict()
    reversed_data = apply(data, "aggregations", list(reversed(data["aggregations"])))
    assert reversed_data["aggregations"] != data["aggregations"]
    assert config_hash(Config.model_validate(reversed_data)) != EXAMPLE_HASH


def test_hash_equal_for_crlf_and_lf_files(tmp_path: Path) -> None:
    lf_text = EXAMPLE.read_bytes().decode("utf-8").replace("\r\n", "\n")
    lf = tmp_path / "lf.yaml"
    crlf = tmp_path / "crlf.yaml"
    lf.write_bytes(lf_text.encode("utf-8"))
    crlf.write_bytes(lf_text.replace("\n", "\r\n").encode("utf-8"))
    assert b"\r\n" in crlf.read_bytes()
    assert b"\r" not in lf.read_bytes()
    assert config_hash(load_config(lf)) == config_hash(load_config(crlf)) == EXAMPLE_HASH


def test_hash_detects_mutation_after_loading() -> None:
    cfg = load_config(EXAMPLE)
    reference = config_hash(cfg)
    cfg.selection.cost_tiebreak.append("latency")  # frozen models do not freeze inner lists
    with pytest.raises(ValidationError):
        config_hash(cfg)
    cfg.selection.cost_tiebreak.pop()
    assert config_hash(cfg) == reference


def test_config_model_is_immutable() -> None:
    cfg = load_config(EXAMPLE)
    with pytest.raises(ValidationError):
        cfg.fpr_targets = [0.1]  # type: ignore[misc]
    assert isinstance(cfg, Config)
