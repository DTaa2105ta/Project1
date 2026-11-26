"""Round-0 configuration selection by weighted mean rank, and its bootstrap stability (plan 7.6).

The rule is frozen in ``selection.*`` of the config and read through
:class:`project1.config.SelectionConfig`; the order of the aggregations is the order of
``Config.aggregations``. Nothing about the rule is hard-coded here except the direction of every
metric (:data:`HIGHER_IS_BETTER`) and a numeric tolerance for comparing mean ranks.

Rule
----
1. **Rank direction.** Per metric in ``selection.metrics``, rank 1 is the best value: the highest
   value for I-AUROC, AU-PRO@0.05 and AU-PRO@0.30, the lowest for FNR@FPR.
2. **Ties.** Metric values are compared by exact equality. Tied values share the average of the
   ranks they span (``tie_handling = average_rank``; ``scipy.stats.rankdata`` method
   ``average``), so three combinations tied for best each get rank 2.
3. **Mean rank.** ``sum(weight * rank) / sum(weights)`` over ``selection.metrics``.
4. **Close set** (``close_set_rule = within_gap_of_best``). The best combination has the lowest
   mean rank. The close set is every combination whose mean rank is at most
   ``selection.close_gap`` above the **best** one's; a difference exactly equal to the gap is
   close. It is anchored to the best and never chains: a combination within the gap of another
   close-set member but not of the best is outside. Mean ranks are compared with
   :data:`RANK_TOLERANCE`.
5. **Cost tiebreak.** Inside the close set, ``selection.cost_tiebreak`` is applied in its listed
   order; each step keeps the combinations with the lowest value (``latency``, then ``vram`` in
   the frozen config). Cost depends only on the resolution (plan 7.6), so the aggregations of one
   resolution always tie here.
6. **Final tiebreak.** If more than one combination is left, ``selection.final_tiebreak`` is
   applied in its listed order: ``mean_rank`` keeps the lowest raw mean rank (within
   :data:`RANK_TOLERANCE`), ``aggregation_order`` keeps the combination whose aggregation has the
   lowest index in ``aggregations``. If the listed steps leave more than one, ``ValueError``.

:func:`selection_stability` bootstraps the dev images and reports how often each combination is
selected and in the close set. It is a report only and is never used to select (plan 7.6).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from project1.core.config import SelectionConfig
from project1.core.stats import DEFAULT_N_REPLICATES, stratified_resample_indices

# Plan 8 and 7.6: AU-PRO and I-AUROC are better when higher; FNR@FPR is better when lower.
HIGHER_IS_BETTER: dict[str, bool] = {
    "I-AUROC": True,
    "AU-PRO@0.05": True,
    "AU-PRO@0.30": True,
    "FNR@FPR": False,
}
# [A] Used only to compare weighted mean ranks; metric and cost values are compared exactly.
RANK_TOLERANCE = 1e-9

# [A] ``SelectionResult.decided_by`` values; the last two are ``final_tiebreak`` step names.
DECIDED_BY_RANK = "rank"
DECIDED_BY_COST = "cost"
DECIDED_BY_MEAN_RANK = "mean_rank"
DECIDED_BY_AGGREGATION_ORDER = "aggregation_order"

# ``selection.tie_handling`` value -> ``scipy.stats.rankdata`` method.
_RANK_METHOD = {"average_rank": "average"}

Combination = tuple[int, str]
"""``(resolution, aggregation)``."""


@dataclass(frozen=True)
class CombinationRow:
    """One round-0 combination: its metrics and its cost (lower latency and VRAM are better).

    ``metrics`` maps metric names to values; keys not in ``selection.metrics`` are ignored.
    ``latency`` and ``vram`` are in any unit the caller chooses; only comparison matters.
    """

    resolution: int
    aggregation: str
    metrics: Mapping[str, float]
    latency: float
    vram: float

    @property
    def combination(self) -> Combination:
        return (self.resolution, self.aggregation)


@dataclass(frozen=True)
class RankRow:
    """Per-metric ranks and weighted mean rank of one combination."""

    combination: Combination
    ranks: dict[str, float]
    mean_rank: float
    in_close_set: bool


@dataclass(frozen=True)
class SelectionResult:
    """The selected combination, the close set and the ranks (both in input row order).

    ``decided_by`` names the step that left exactly one combination: ``rank`` (close set of
    one), ``cost``, ``mean_rank`` or ``aggregation_order``.
    """

    selected: Combination
    close_set: tuple[Combination, ...]
    ranks: tuple[RankRow, ...]
    decided_by: str


@dataclass(frozen=True)
class StabilityResult:
    """How often each combination was selected / in the close set over the bootstrap replicates.

    Both mappings have one key per combination (zeros included) in the first replicate's table
    order; ``selected_frequency`` sums to 1.
    """

    n_replicates: int
    seed: int
    selected_frequency: dict[Combination, float]
    close_set_frequency: dict[Combination, float]


def select_configuration(
    table: Sequence[CombinationRow],
    selection_cfg: SelectionConfig,
    aggregations: Sequence[str],
) -> SelectionResult:
    """Select one combination by the frozen rule; the module docstring states the rule.

    ``aggregations`` is ``Config.aggregations``; its list order is the aggregation order.
    Raises ``ValueError`` naming the field for an empty table, a duplicate (resolution,
    aggregation) pair, a row without a metric of ``selection.metrics``, a non-finite metric,
    latency or VRAM, a negative latency or VRAM, an aggregation not in ``aggregations``, two rows
    of one resolution with different latency or VRAM, or when the listed tiebreak steps leave more
    than one combination.
    """
    _validate_table(table, selection_cfg, aggregations)
    ranks = _rank_matrix(table, selection_cfg)
    weights = np.asarray(selection_cfg.weights, dtype=float)
    mean_ranks = ranks @ weights / weights.sum()
    in_close = mean_ranks <= mean_ranks.min() + selection_cfg.close_gap + RANK_TOLERANCE
    close = [int(i) for i in np.flatnonzero(in_close)]
    selected, decided_by = _break_ties(table, close, mean_ranks, selection_cfg, aggregations)
    rows = tuple(
        RankRow(
            combination=row.combination,
            ranks={m: float(ranks[i, j]) for j, m in enumerate(selection_cfg.metrics)},
            mean_rank=float(mean_ranks[i]),
            in_close_set=bool(in_close[i]),
        )
        for i, row in enumerate(table)
    )
    return SelectionResult(
        selected=table[selected].combination,
        close_set=tuple(table[i].combination for i in close),
        ranks=rows,
        decided_by=decided_by,
    )


def selection_stability(
    table_fn: Callable[[np.ndarray], Sequence[CombinationRow]],
    labels: object,
    selection_cfg: SelectionConfig,
    aggregations: Sequence[str],
    *,
    n_replicates: int = DEFAULT_N_REPLICATES,
    seed: int,
) -> StabilityResult:
    """Selection frequencies over stratified bootstrap resamples of the dev images (report only).

    Replicate ``r`` calls ``table_fn(row_r)`` with the ``r``-th row (1-D ``int64`` image
    indices) of :func:`project1.stats.stratified_resample_indices`, then
    :func:`select_configuration` on the returned table. ``seed`` is required and is never
    ``split.seed``. A ``ValueError`` from ``table_fn`` or ``select_configuration`` propagates.
    Raises ``ValueError`` if a replicate table has other combinations than the first one's.
    """
    rows = stratified_resample_indices(labels, n_replicates, seed)
    selected_count: dict[Combination, int] = {}
    close_count: dict[Combination, int] = {}
    for index_row in rows:
        table = table_fn(index_row)
        result = select_configuration(table, selection_cfg, aggregations)
        combinations = [row.combination for row in table]
        if not selected_count:
            selected_count = dict.fromkeys(combinations, 0)
            close_count = dict.fromkeys(combinations, 0)
        elif set(combinations) != set(selected_count):
            raise ValueError(
                "table_fn: a replicate table has combinations "
                f"{sorted(combinations)} but the first replicate has {sorted(selected_count)}"
            )
        selected_count[result.selected] += 1
        for combination in result.close_set:
            close_count[combination] += 1
    n = len(rows)
    return StabilityResult(
        n_replicates=n,
        seed=seed,
        selected_frequency={c: k / n for c, k in selected_count.items()},
        close_set_frequency={c: k / n for c, k in close_count.items()},
    )


def _validate_table(
    table: Sequence[CombinationRow], selection_cfg: SelectionConfig, aggregations: Sequence[str]
) -> None:
    if len(table) == 0:
        raise ValueError("table: is empty, at least one combination is needed")
    seen: set[Combination] = set()
    cost_of: dict[int, tuple[float, float]] = {}
    for row in table:
        label = f"table row {row.combination}"
        if row.combination in seen:
            raise ValueError(f"table: duplicate combination {row.combination}")
        seen.add(row.combination)
        if row.aggregation not in aggregations:
            raise ValueError(f"{label}: aggregation is not in aggregations {list(aggregations)}")
        for name in selection_cfg.metrics:
            if name not in row.metrics:
                raise ValueError(f"{label}: metrics has no value for {name!r}")
            _check_finite(f"{label}: metrics[{name!r}]", row.metrics[name])
        for name in ("latency", "vram"):
            value = getattr(row, name)
            _check_finite(f"{label}: {name}", value)
            if value < 0:
                raise ValueError(f"{label}: {name} is negative ({value!r})")
        cost = (row.latency, row.vram)
        if cost_of.setdefault(row.resolution, cost) != cost:
            raise ValueError(
                f"{label}: latency/vram differ from another row of resolution {row.resolution}; "
                "cost depends only on the resolution (plan 7.6)"
            )


def _check_finite(field: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{field}: must be finite, got {value!r}")


def _rank_matrix(table: Sequence[CombinationRow], selection_cfg: SelectionConfig) -> np.ndarray:
    """Ranks, shape ``(n_combinations, n_metrics)``; rank 1 = best, ties share the average."""
    method = _RANK_METHOD[selection_cfg.tie_handling]
    columns = []
    for name in selection_cfg.metrics:
        values = np.array([row.metrics[name] for row in table], dtype=float)
        best_first = -values if HIGHER_IS_BETTER[name] else values
        columns.append(rankdata(best_first, method=method))
    return np.column_stack(columns)


def _break_ties(
    table: Sequence[CombinationRow],
    close: list[int],
    mean_ranks: np.ndarray,
    selection_cfg: SelectionConfig,
    aggregations: Sequence[str],
) -> tuple[int, str]:
    """Return the index of the selected row and the step that left exactly one."""
    if len(close) == 1:
        return close[0], DECIDED_BY_RANK
    for criterion in selection_cfg.cost_tiebreak:
        lowest = min(getattr(table[i], criterion) for i in close)
        close = [i for i in close if getattr(table[i], criterion) == lowest]
        if len(close) == 1:
            return close[0], DECIDED_BY_COST
    for step in selection_cfg.final_tiebreak:
        if step == DECIDED_BY_MEAN_RANK:
            lowest = min(mean_ranks[i] for i in close)
            close = [i for i in close if mean_ranks[i] <= lowest + RANK_TOLERANCE]
        else:
            first = min(aggregations.index(table[i].aggregation) for i in close)
            close = [i for i in close if aggregations.index(table[i].aggregation) == first]
        if len(close) == 1:
            return close[0], step
    tied = [table[i].combination for i in close]
    raise ValueError(
        f"selection: cost_tiebreak {selection_cfg.cost_tiebreak} and final_tiebreak "
        f"{selection_cfg.final_tiebreak} leave more than one combination: {tied}"
    )
