"""Frozen-protocol configuration: schema, YAML loader and stable hash.

Every frozen protocol parameter (plan 7.1, 7.2, 7.6) is read from one YAML file and validated
by the pydantic models below. The schema defines only the *shape* and the documented defaults
(plan 7.6 table); the real frozen values live in the YAML file (task #4), never in code.

Training seeds are deliberately **not** part of this schema: they are per-run values, so that
run-to-run variance can still be measured (plan O4). ``extra="forbid"`` makes a stray
``training_seed`` key in the frozen file an error rather than a silent part of the hash.

Supported values
----------------
* ``selection.tie_handling``: ``average_rank`` (tied scores share the mean of their ranks).
* ``selection.cost_tiebreak``: a non-empty ordered list without duplicates drawn from
  ``latency`` and ``vram``; the order is the tie-break order (default ``[latency, vram]``).
* ``selection.close_set_rule``: ``within_gap_of_best``.
* ``selection.final_tiebreak``: a non-empty ordered list without duplicates drawn from
  ``mean_rank`` and ``aggregation_order`` (default ``[mean_rank, aggregation_order]``).
  ``aggregation_order`` means the order of the ``aggregations`` list in this config, so that
  list's order is meaningful and is part of the hash.
* ``selection.metrics``: names from ``KNOWN_METRICS`` (the co-primary metrics, plan 8).

Hash normalization (:func:`config_hash`)
----------------------------------------
The hash is computed over the *validated* configuration, not over file bytes:

1. Validate and fill schema defaults (so an omitted key equal to its default hashes the same).
2. Dump to plain JSON types (``model_dump(mode="json")``).
3. Serialize with ``json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=True)``:
   object keys are sorted, lists keep their order, no whitespace, ASCII only.
4. Numbers: integers are written as integers; floats use Python's shortest round-trip ``repr``
   (``0.5``, ``1.0``, ``0.05``), so ``0.50`` and ``0.5`` agree. Float fields are always floats
   after validation, so ``1`` and ``1.0`` agree. NaN/inf are rejected by the schema, and
   ``-0.0`` is normalized to ``0.0`` (only ``close_gap`` can be zero), so ``0`` and ``-0.0``
   agree. Write numbers in plain decimal form (``0.01``): PyYAML (YAML 1.1) reads ``1e-2`` as a
   *string*, which the schema rejects.
5. UTF-8 encode and take ``sha256``; the result is 64 lowercase hex characters.

Comments, whitespace, key order and line endings in the YAML file therefore never matter.
The loader also normalizes CRLF/CR to LF before parsing.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

KNOWN_METRICS = ("I-AUROC", "AU-PRO@0.05", "AU-PRO@0.30", "FNR@FPR")
"""Co-primary metrics (plan 8) that ``selection.metrics`` may name."""

MetricName = Literal["I-AUROC", "AU-PRO@0.05", "AU-PRO@0.30", "FNR@FPR"]
TieHandling = Literal["average_rank"]
CostCriterion = Literal["latency", "vram"]
CloseSetRule = Literal["within_gap_of_best"]
FinalTiebreakStep = Literal["mean_rank", "aggregation_order"]


def _real(value: Any) -> Any:
    """Accept ints and floats only: no bool (``True`` == 1) and no numeric strings."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("must be a number (int or float)")
    return value


def _no_negative_zero(value: float) -> float:
    """Map ``-0.0`` to ``0.0`` (``-0.0 + 0.0 == 0.0``) so that both hash the same."""
    return value + 0.0


def _unique[T](items: list[T]) -> list[T]:
    if len(set(items)) != len(items):
        raise ValueError("entries must be unique (duplicates found)")
    return items


PositiveReal = Annotated[float, BeforeValidator(_real), Field(gt=0, allow_inf_nan=False)]
NonNegativeReal = Annotated[
    float,
    BeforeValidator(_real),
    Field(ge=0, allow_inf_nan=False),
    AfterValidator(_no_negative_zero),
]
# Rates in (0, 1] (image-level FPR targets) and in (0, 1) (pixel-level FPR targets).
RateUpTo1 = Annotated[float, BeforeValidator(_real), Field(gt=0, le=1, allow_inf_nan=False)]
RateBelow1 = Annotated[float, BeforeValidator(_real), Field(gt=0, lt=1, allow_inf_nan=False)]
StrictInt = Annotated[int, Field(strict=True)]
PositiveStrictInt = Annotated[int, Field(strict=True, gt=0)]
# Stripped *before* the uniqueness check, so ["max", " max"] is a duplicate, not two entries.
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _unique_list[T](item: Any) -> Any:
    """Non-empty list of ``item`` without duplicates."""
    return Annotated[list[item], Field(min_length=1), AfterValidator(_unique)]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitRatio(_Frozen):
    """Dev/holdout ratio (plan 7.2). Both parts positive and summing to 1."""

    dev: PositiveReal
    holdout: PositiveReal

    @model_validator(mode="after")
    def _sum_to_one(self) -> "SplitRatio":
        # Tolerance comparison (abs 1e-9), never ``==``: float sums such as 0.1 + 0.2 miss 1.
        if not math.isclose(self.dev + self.holdout, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"dev + holdout must sum to 1, got {self.dev + self.holdout!r}")
        return self


class SplitConfig(_Frozen):
    """Dev/holdout split parameters (plan 7.2)."""

    ratio: SplitRatio
    seed: StrictInt = 42
    """Used **only** for the dev/holdout split; training seeds are separate."""


class SelectionConfig(_Frozen):
    """Round-0 configuration selection rule (plan 7.6 table).

    Supported values: ``tie_handling`` = ``average_rank``; ``cost_tiebreak`` = ordered,
    duplicate-free, non-empty list from ``latency``, ``vram``; ``close_set_rule`` =
    ``within_gap_of_best``; ``final_tiebreak`` = ordered, duplicate-free, non-empty list from
    ``mean_rank``, ``aggregation_order``; ``metrics`` = non-empty, duplicate-free list from
    ``KNOWN_METRICS``; ``weights`` = one value > 0 per metric (equal values are allowed).
    """

    metrics: _unique_list(MetricName) = Field(default_factory=lambda: list(KNOWN_METRICS))
    weights: list[PositiveReal] | None = Field(default=None, validate_default=True)
    """One weight (> 0) per metric; omitted means equal weights (1.0 each)."""
    tie_handling: TieHandling = "average_rank"
    close_gap: NonNegativeReal = 0.5
    cost_tiebreak: _unique_list(CostCriterion) = Field(default_factory=lambda: ["latency", "vram"])
    close_set_rule: CloseSetRule = "within_gap_of_best"
    final_tiebreak: _unique_list(FinalTiebreakStep) = Field(
        default_factory=lambda: ["mean_rank", "aggregation_order"]
    )

    @field_validator("weights", mode="after")
    @classmethod
    def _weights_match_metrics(
        cls, weights: list[float] | None, info: ValidationInfo
    ) -> list[float] | None:
        metrics = info.data.get("metrics")
        if metrics is None:  # metrics itself failed validation; that error is already reported
            return weights
        if weights is None:
            return [1.0] * len(metrics)
        if len(weights) != len(metrics):
            raise ValueError(
                f"weights has {len(weights)} entries but selection.metrics has {len(metrics)}"
            )
        return weights


class RecallBySizeConfig(_Frozen):
    """Pixel-level thresholds for recall by defect size (secondary metric, plan 8)."""

    pixel_fpr_targets: _unique_list(RateBelow1) = Field(default_factory=lambda: [0.05, 0.01])
    """Each in (0, 1); the first element is the primary one."""


class Config(_Frozen):
    """The complete frozen protocol configuration."""

    resolutions: _unique_list(PositiveStrictInt)
    aggregations: _unique_list(NonEmptyStr)
    """Pixel-score aggregations; list order is meaningful (see ``final_tiebreak``)."""
    fpr_targets: _unique_list(RateUpTo1) = Field(default_factory=lambda: [0.05])
    split: SplitConfig
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    recall_by_size: RecallBySizeConfig = Field(default_factory=RecallBySizeConfig)


class _StrictYamlLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of keeping the last one."""


def _construct_unique_mapping(
    loader: _StrictYamlLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        except TypeError:  # unhashable key: let the parent constructor report it
            break
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_StrictYamlLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def load_config(path: str | Path) -> Config:
    """Read a YAML file and return the validated :class:`Config`.

    Line endings are normalized to LF first. Raises ``pydantic.ValidationError`` (naming the
    offending field) for invalid content, ``yaml.YAMLError`` for malformed or duplicate-key
    YAML.
    """
    text = Path(path).read_bytes().decode("utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw = yaml.load(text, Loader=_StrictYamlLoader)  # noqa: S506 - SafeLoader subclass
    return Config.model_validate(raw)


def config_hash(cfg: Config) -> str:
    """Stable sha256 (64 lowercase hex chars) of the validated configuration.

    See the module docstring for the normalization rule.
    """
    validated = Config.model_validate(cfg.model_dump())  # guards against in-place mutation
    canonical = json.dumps(
        validated.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
