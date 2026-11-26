"""Tests for project1.selection: weighted mean-rank selection and its bootstrap stability.

All data is synthetic and CPU-only. The rule parameters, the resolutions and the aggregation
names come from ``configs/round0.yaml`` through ``load_config``; fixture metric values, costs and
replicate counts are test-only numbers, with the hand-computed ranks written next to them.
Resolutions and aggregations are addressed by their index in the config lists (``r0, r1, r2``
and ``a0, a1, a2``).
"""

import math
import random
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from project1.core.config import KNOWN_METRICS, SelectionConfig, load_config
from project1.core.selection import (
    DECIDED_BY_AGGREGATION_ORDER,
    DECIDED_BY_COST,
    DECIDED_BY_MEAN_RANK,
    DECIDED_BY_RANK,
    HIGHER_IS_BETTER,
    RANK_TOLERANCE,
    CombinationRow,
    SelectionResult,
    StabilityResult,
    select_configuration,
    selection_stability,
)

CFG = load_config(Path(__file__).parents[1] / "configs" / "round0.yaml")
RES = CFG.resolutions
AGG = CFG.aggregations
AUROC, AP05, AP30, FNR = KNOWN_METRICS
R = 40  # test-only replicate count, small for speed


def _sel(**changes) -> SelectionConfig:
    """The frozen selection config with some fields replaced (validated again)."""
    return SelectionConfig(**{**CFG.selection.model_dump(), **changes})


def _auroc_only(**changes) -> SelectionConfig:
    return _sel(metrics=[AUROC], weights=[1.0], **changes)


def _row(r, a, auroc, ap05=0.5, ap30=0.5, fnr=0.5, *, cost=None):
    """Row for resolution index r, aggregation index a. Default cost grows with r."""
    latency, vram = cost if cost is not None else (10.0 * (r + 1), 100.0 * (r + 1))
    return CombinationRow(
        resolution=RES[r],
        aggregation=AGG[a],
        metrics={AUROC: auroc, AP05: ap05, AP30: ap30, FNR: fnr},
        latency=latency,
        vram=vram,
    )


def _combo(r, a):
    return (RES[r], AGG[a])


def _table_9():
    """Nine combinations; AU-PRO and FNR@FPR depend on the resolution only.

    I-AUROC (distinct): r0 = .90 .91 .92, r1 = .93 .94 .95, r2 = .96 .97 .98 for a0 a1 a2.
    AU-PRO@0.05 = .3 / .4 / .5 and AU-PRO@0.30 = .5 / .6 / .7 for r0 / r1 / r2.
    FNR@FPR = .30 / .20 / .10 for r0 / r1 / r2.

    Ranks (rank 1 best), rows in input order r0a0 r0a1 r0a2 r1a0 r1a1 r1a2 r2a0 r2a1 r2a2:
      I-AUROC     9 8 7 | 6 5 4 | 3 2 1
      AU-PRO@0.05 8 8 8 | 5 5 5 | 2 2 2   (three tied rows share the average of their ranks)
      AU-PRO@0.30 8 8 8 | 5 5 5 | 2 2 2
      FNR@FPR     8 8 8 | 5 5 5 | 2 2 2
    Mean rank (equal weights) = (I-AUROC rank + 3 * block rank) / 4:
      8.25 8.0 7.75 | 5.25 5.0 4.75 | 2.25 2.0 1.75
    """
    rows = []
    for r in range(3):
        for a in range(3):
            rows.append(
                _row(
                    r,
                    a,
                    auroc=0.90 + 0.03 * r + 0.01 * a,
                    ap05=0.3 + 0.1 * r,
                    ap30=0.5 + 0.1 * r,
                    fnr=0.30 - 0.10 * r,
                )
            )
    return rows


def _table_chain():
    """Four combinations ranked 1 2 3 4 by I-AUROC alone; cost makes r2 the cheapest in latency.

    Order: (r0,a0) .9 | (r1,a0) .8 | (r2,a0) .7 | (r0,a1) .6, so ranks 1, 2, 3, 4.
    Latency r0 = 30, r1 = 20, r2 = 10; VRAM r0 = 1, r1 = 2, r2 = 3 (test-only costs).
    """
    costs = {0: (30.0, 1.0), 1: (20.0, 2.0), 2: (10.0, 3.0)}
    return [
        _row(r, a, auroc, cost=costs[r])
        for (r, a, auroc) in [(0, 0, 0.9), (1, 0, 0.8), (2, 0, 0.7), (0, 1, 0.6)]
    ]


def _select(table, selection_cfg=None, aggregations=None):
    return select_configuration(
        table, selection_cfg or CFG.selection, aggregations if aggregations else AGG
    )


# ----------------------------------------------------------------- constants and ranking


def test_higher_is_better_keys_match_known_metrics():
    assert set(HIGHER_IS_BETTER) == set(KNOWN_METRICS)
    assert HIGHER_IS_BETTER[AUROC] and HIGHER_IS_BETTER[AP05] and HIGHER_IS_BETTER[AP30]
    assert not HIGHER_IS_BETTER[FNR]


def test_lowest_fnr_gets_the_best_rank():
    table = [_row(0, 0, 0.5, fnr=0.30), _row(1, 0, 0.5, fnr=0.10), _row(2, 0, 0.5, fnr=0.20)]
    result = _select(table)
    assert [rr.ranks[FNR] for rr in result.ranks] == [3.0, 1.0, 2.0]
    # I-AUROC higher is better: the highest value gets rank 1
    table = [_row(0, 0, 0.7), _row(1, 0, 0.9), _row(2, 0, 0.8)]
    assert [rr.ranks[AUROC] for rr in _select(table).ranks] == [3.0, 1.0, 2.0]


def test_three_way_tie_for_best_gets_rank_two():
    # I-AUROC .9 .9 .9 .5 -> ranks 2 2 2 4 (the tied three span ranks 1, 2, 3)
    table = [_row(0, 0, 0.9), _row(1, 0, 0.9), _row(2, 0, 0.9), _row(0, 1, 0.5)]
    result = _select(table, _auroc_only())
    assert [rr.ranks[AUROC] for rr in result.ranks] == [2.0, 2.0, 2.0, 4.0]
    assert [rr.mean_rank for rr in result.ranks] == [2.0, 2.0, 2.0, 4.0]
    assert [rr.combination for rr in result.ranks] == [
        _combo(0, 0),
        _combo(1, 0),
        _combo(2, 0),
        _combo(0, 1),
    ]


def test_nine_row_table_ranks_and_mean_ranks_match_hand_computation():
    result = _select(_table_9())
    assert [rr.mean_rank for rr in result.ranks] == [
        8.25,
        8.0,
        7.75,
        5.25,
        5.0,
        4.75,
        2.25,
        2.0,
        1.75,
    ]
    last = result.ranks[-1]
    assert last.ranks == {AUROC: 1.0, AP05: 2.0, AP30: 2.0, FNR: 2.0}
    first = result.ranks[0]
    assert first.ranks == {AUROC: 9.0, AP05: 8.0, AP30: 8.0, FNR: 8.0}


def test_au_pro_identical_across_aggregations_leaves_them_to_image_metrics_and_tiebreak():
    # (d) the three aggregations of r2 tie on both AU-PRO metrics (rank 2 each) and on FNR@FPR;
    # only I-AUROC separates them, so the raw mean rank decides: r2a2 (1.75).
    result = _select(_table_9())
    assert result.close_set == (_combo(2, 0), _combo(2, 1), _combo(2, 2))
    assert result.selected == _combo(2, 2)
    assert result.decided_by == DECIDED_BY_MEAN_RANK


# ----------------------------------------------------------------- close set


def test_close_set_difference_equal_to_gap_is_in():
    # Frozen gap: r2a0 (2.25) is exactly 0.5 above the best (1.75) -> in the set.
    result = _select(_table_9())
    assert CFG.selection.close_gap == 2.25 - 1.75
    assert _combo(2, 0) in result.close_set
    assert [rr.in_close_set for rr in result.ranks] == [False] * 6 + [True] * 3


def test_close_set_slightly_larger_difference_is_out():
    result = _select(_table_9(), _sel(close_gap=0.49))
    assert result.close_set == (_combo(2, 1), _combo(2, 2))  # 2.0 and 1.75; 2.25 is 0.5 > 0.49


def test_close_set_is_anchored_to_best_without_chaining():
    # Ranks 1 2 3 4 by I-AUROC. Gap 1.0: rank 2 is exactly 1.0 above the best (in);
    # rank 3 is within 1.0 of the member of rank 2 but 2.0 above the best (out).
    result = _select(_table_chain(), _auroc_only(close_gap=1.0))
    assert result.close_set == (_combo(0, 0), _combo(1, 0))
    # Gap slightly below the step: only the best remains.
    result = _select(_table_chain(), _auroc_only(close_gap=0.99))
    assert result.close_set == (_combo(0, 0),)


def test_close_set_comparison_uses_rank_tolerance():
    # Weights 1:2. X has ranks (I-AUROC 1, FNR 2) -> 5/3; Y has (2, 1) -> 4/3. The difference
    # is exactly 1/3 in real numbers but one float step above 1/3, so only RANK_TOLERANCE
    # keeps X in the close set.
    x = _row(0, 0, auroc=0.9, fnr=0.4)
    y = _row(1, 0, auroc=0.8, fnr=0.2)
    cfg = _sel(metrics=[AUROC, FNR], weights=[1.0, 2.0], close_gap=1 / 3)
    result = _select([x, y], cfg)
    mean = {rr.combination: rr.mean_rank for rr in result.ranks}
    assert mean[x.combination] - mean[y.combination] > cfg.close_gap
    assert mean[x.combination] - mean[y.combination] - cfg.close_gap <= RANK_TOLERANCE
    assert result.close_set == (x.combination, y.combination)


# ----------------------------------------------------------------- tiebreaks and decided_by


def test_decided_by_rank_when_close_set_has_one_combination():
    result = _select(_table_chain(), _auroc_only())  # frozen gap 0.5 < step 1
    assert result.close_set == (_combo(0, 0),)
    assert result.selected == _combo(0, 0)
    assert result.decided_by == DECIDED_BY_RANK


def test_decided_by_cost_lowest_latency_first():
    result = _select(_table_chain(), _auroc_only(close_gap=1.0))
    # close set {(r0,a0) latency 30, (r1,a0) latency 20}: the lower latency wins
    assert result.selected == _combo(1, 0)
    assert result.decided_by == DECIDED_BY_COST


def test_cost_tiebreak_reversed_picks_lowest_vram_first():
    cfg = _auroc_only(close_gap=1.0, cost_tiebreak=list(reversed(CFG.selection.cost_tiebreak)))
    result = _select(_table_chain(), cfg)
    # VRAM r0 = 1 < r1 = 2 -> (r0,a0)
    assert result.selected == _combo(0, 0)
    assert result.decided_by == DECIDED_BY_COST


def test_second_cost_step_applies_when_first_is_tied():
    # Different resolutions with the same latency but different VRAM: vram decides.
    table = [
        _row(0, 0, 0.9, cost=(10.0, 5.0)),
        _row(1, 0, 0.9, cost=(10.0, 3.0)),
    ]
    result = _select(table, _auroc_only())
    assert result.selected == _combo(1, 0)
    assert result.decided_by == DECIDED_BY_COST


def test_tied_cost_resolved_by_raw_mean_rank():
    # (c) same resolution, different aggregation: cost is identical. Within the close set the
    # lowest raw mean rank wins (r2a2, 1.75 against 2.0 and 2.25).
    result = _select(_table_9())
    assert result.selected == _combo(2, 2)
    assert result.decided_by == DECIDED_BY_MEAN_RANK


def test_tied_cost_and_mean_rank_resolved_by_aggregation_order():
    # (c) (r0,a0) and (r0,a1) have identical metrics: ranks 1.5 on every metric -> mean 1.5;
    # (r1,a0) and (r1,a1) are identical and worse: rank 3.5 -> mean 3.5. The close set is the two
    # r0 rows, with equal cost and equal mean rank, so the aggregation order picks a0 although
    # a1 comes first in the table.
    good = {"auroc": 0.9, "ap05": 0.9, "ap30": 0.9, "fnr": 0.1}
    bad = {"auroc": 0.5, "ap05": 0.5, "ap30": 0.5, "fnr": 0.9}
    table = [_row(0, 1, **good), _row(0, 0, **good), _row(1, 0, **bad), _row(1, 1, **bad)]
    result = _select(table)
    assert [rr.mean_rank for rr in result.ranks] == [1.5, 1.5, 3.5, 3.5]
    assert result.close_set == (_combo(0, 1), _combo(0, 0))
    assert result.selected == _combo(0, 0)
    assert result.decided_by == DECIDED_BY_AGGREGATION_ORDER
    # The aggregation order is the order of the list passed in.
    result = _select(table, aggregations=list(reversed(AGG)))
    assert result.selected == _combo(0, 1)


def test_final_tiebreak_reversed_applies_aggregation_order_before_mean_rank():
    cfg = _sel(final_tiebreak=list(reversed(CFG.selection.final_tiebreak)))
    result = _select(_table_9(), cfg)
    # close set r2a0 r2a1 r2a2; the first aggregation in the list wins before the mean rank
    assert result.selected == _combo(2, 0)
    assert result.decided_by == DECIDED_BY_AGGREGATION_ORDER


def test_unresolved_tie_raises_value_error():
    # Different resolutions with equal cost, equal metrics and the same aggregation.
    table = [_row(0, 0, 0.9, cost=(1.0, 1.0)), _row(1, 0, 0.9, cost=(1.0, 1.0))]
    with pytest.raises(ValueError, match="more than one combination"):
        _select(table, _auroc_only())
    # A final_tiebreak without aggregation_order cannot separate two aggregations of one resolution.
    table = [_row(0, 0, 0.9), _row(0, 1, 0.9)]
    with pytest.raises(ValueError, match="more than one combination"):
        _select(table, _auroc_only(final_tiebreak=[DECIDED_BY_MEAN_RANK]))


def test_selected_is_invariant_to_row_permutation():
    for table in (_table_9(), _table_chain()):
        for cfg in (CFG.selection, _auroc_only(close_gap=1.0)):
            expected = _select(table, cfg)
            rng = random.Random(0)
            for _ in range(8):
                shuffled = table[:]
                rng.shuffle(shuffled)
                result = _select(shuffled, cfg)
                assert result.selected == expected.selected
                assert result.decided_by == expected.decided_by
                assert set(result.close_set) == set(expected.close_set)


# ----------------------------------------------------------------- config is really read


def test_close_gap_is_read_from_config():
    wide = _select(_table_9(), _sel(close_gap=4.0))
    # best 1.75; <= 5.75 -> everything of r2 (<= 2.25) and r1 (<= 5.25), not r0 (>= 7.75)
    assert len(wide.close_set) == 6
    narrow = _select(_table_9(), _sel(close_gap=0.0))
    assert narrow.close_set == (_combo(2, 2),)
    assert narrow.decided_by == DECIDED_BY_RANK


def test_weights_are_read_from_config():
    # X: I-AUROC rank 1, FNR rank 2. Y: I-AUROC rank 2, FNR rank 1. Gap 0.1 keeps the sets apart.
    x = _row(0, 0, auroc=0.9, fnr=0.4)
    y = _row(1, 0, auroc=0.8, fnr=0.2)
    heavy_auroc = _sel(metrics=[AUROC, FNR], weights=[3.0, 1.0], close_gap=0.1)
    heavy_fnr = _sel(metrics=[AUROC, FNR], weights=[1.0, 3.0], close_gap=0.1)
    # [3, 1]: X = (3*1 + 2) / 4 = 1.25, Y = (3*2 + 1) / 4 = 1.75 -> X
    assert _select([x, y], heavy_auroc).selected == x.combination
    # [1, 3]: X = (1 + 3*2) / 4 = 1.75, Y = (2 + 3*1) / 4 = 1.25 -> Y
    assert _select([x, y], heavy_fnr).selected == y.combination


def test_metric_subset_is_read_from_config():
    full = _select(_table_9())
    only_auroc = _select(_table_9(), _auroc_only())
    assert len(full.close_set) == 3
    assert only_auroc.close_set == (_combo(2, 2),)  # I-AUROC ranks 1 and 2 differ by 1 > 0.5
    assert only_auroc.decided_by == DECIDED_BY_RANK
    assert set(only_auroc.ranks[0].ranks) == {AUROC}


def test_metric_subset_ignores_extra_metric_keys_and_missing_unused_ones():
    row = CombinationRow(RES[0], AGG[0], {AUROC: 0.9, "P-AP": 0.1}, 1.0, 1.0)
    assert _select([row], _auroc_only()).selected == _combo(0, 0)


def test_results_are_frozen_dataclasses():
    result = _select(_table_chain(), _auroc_only())
    assert isinstance(result, SelectionResult)
    with pytest.raises(FrozenInstanceError):
        result.selected = _combo(1, 0)  # type: ignore[misc]
    assert replace(result, decided_by="x").decided_by == "x"


# ----------------------------------------------------------------- invalid input


def test_empty_table_raises():
    with pytest.raises(ValueError, match="table: is empty"):
        _select([])


def test_duplicate_combination_raises():
    with pytest.raises(ValueError, match="duplicate combination"):
        _select([_row(0, 0, 0.9), _row(0, 0, 0.8)])


def test_row_lacking_a_selected_metric_raises():
    row = CombinationRow(RES[0], AGG[0], {AUROC: 0.9}, 1.0, 1.0)
    with pytest.raises(ValueError, match=r"no value for 'AU-PRO@0\.05'"):
        _select([row])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_values_raise(bad):
    with pytest.raises(ValueError, match=r"metrics\['FNR@FPR'\]: must be finite"):
        _select([_row(0, 0, 0.9, fnr=bad)])
    row = _row(0, 0, 0.9)
    with pytest.raises(ValueError, match="latency: must be finite"):
        _select([replace(row, latency=bad)])
    with pytest.raises(ValueError, match="vram: must be finite"):
        _select([replace(row, vram=bad)])


def test_negative_latency_or_vram_raises():
    row = _row(0, 0, 0.9)
    with pytest.raises(ValueError, match="latency is negative"):
        _select([replace(row, latency=-1.0)])
    with pytest.raises(ValueError, match="vram is negative"):
        _select([replace(row, vram=-1.0)])


def test_aggregation_not_in_aggregations_raises():
    row = replace(_row(0, 0, 0.9), aggregation="not_an_aggregation")
    with pytest.raises(ValueError, match="aggregation is not in aggregations"):
        _select([row])


def test_same_resolution_with_different_cost_raises():
    a = _row(0, 0, 0.9, cost=(1.0, 1.0))
    with pytest.raises(ValueError, match="cost depends only on the resolution"):
        _select([a, replace(_row(0, 1, 0.8), latency=2.0, vram=1.0)])
    with pytest.raises(ValueError, match="cost depends only on the resolution"):
        _select([a, replace(_row(0, 1, 0.8), latency=1.0, vram=2.0)])


# ----------------------------------------------------------------- selection_stability


N_IMAGES = 20
LABELS = np.array([0] * 12 + [1] * 8)


def _fake_table_fn(calls=None):
    """Two combinations: A (r0, lower latency) scores the share of even indices, B scores 0.5."""

    def table_fn(idx):
        if calls is not None:
            calls.append(idx)
        a = float(np.mean(idx % 2 == 0))
        return [
            _row(0, 0, a, cost=(1.0, 1.0)),
            _row(1, 0, 0.5, cost=(2.0, 2.0)),
        ]

    return table_fn


def test_stability_frequencies_are_consistent():
    cfg = _auroc_only(close_gap=0.5)
    result = selection_stability(_fake_table_fn(), LABELS, cfg, AGG, n_replicates=R, seed=3)
    assert isinstance(result, StabilityResult)
    assert result.n_replicates == R and result.seed == 3
    keys = {_combo(0, 0), _combo(1, 0)}
    assert set(result.selected_frequency) == keys == set(result.close_set_frequency)
    assert math.isclose(sum(result.selected_frequency.values()), 1.0, abs_tol=RANK_TOLERANCE)
    for key in keys:
        assert 0.0 <= result.close_set_frequency[key] <= 1.0
        assert result.close_set_frequency[key] >= result.selected_frequency[key]


def test_stability_close_set_frequency_with_wide_gap_is_one():
    cfg = _auroc_only(close_gap=1.0)  # ranks differ by at most 1: both always close (or tied)
    result = selection_stability(_fake_table_fn(), LABELS, cfg, AGG, n_replicates=R, seed=3)
    assert result.close_set_frequency == {_combo(0, 0): 1.0, _combo(1, 0): 1.0}


def test_stability_keeps_zero_frequencies():
    # B never wins: A has the better I-AUROC in every replicate (1.0 against .0)
    def table_fn(idx):
        return [_row(0, 0, 1.0), _row(1, 0, 0.0)]

    result = selection_stability(table_fn, LABELS, _auroc_only(), AGG, n_replicates=R, seed=0)
    assert result.selected_frequency == {_combo(0, 0): 1.0, _combo(1, 0): 0.0}
    assert result.close_set_frequency == {_combo(0, 0): 1.0, _combo(1, 0): 0.0}


def test_stability_same_seed_gives_equal_result_and_rows_are_int64_vectors():
    calls: list[np.ndarray] = []
    cfg = _auroc_only()
    first = selection_stability(_fake_table_fn(calls), LABELS, cfg, AGG, n_replicates=R, seed=11)
    again = selection_stability(_fake_table_fn(), LABELS, cfg, AGG, n_replicates=R, seed=11)
    assert first == again
    assert len(calls) == R
    assert all(c.dtype == np.int64 and c.shape == (N_IMAGES,) for c in calls)
    assert all(int(c.min()) >= 0 and int(c.max()) < N_IMAGES for c in calls)


def test_stability_value_error_from_table_fn_is_not_caught():
    def table_fn(idx):
        raise ValueError("boom from table_fn")

    with pytest.raises(ValueError, match="boom from table_fn"):
        selection_stability(table_fn, LABELS, CFG.selection, AGG, n_replicates=R, seed=0)


def test_stability_value_error_from_selection_is_not_caught():
    with pytest.raises(ValueError, match="table: is empty"):
        selection_stability(lambda idx: [], LABELS, CFG.selection, AGG, n_replicates=R, seed=0)


def test_stability_mismatched_combinations_raise():
    calls = []

    def table_fn(idx):
        calls.append(1)
        second = _row(1, 0, 0.5) if len(calls) == 1 else _row(2, 0, 0.5)
        return [_row(0, 0, 0.9), second]

    with pytest.raises(ValueError, match="a replicate table has combinations"):
        selection_stability(table_fn, LABELS, _auroc_only(), AGG, n_replicates=R, seed=0)


def test_stability_seed_is_required():
    with pytest.raises(TypeError):
        selection_stability(_fake_table_fn(), LABELS, CFG.selection, AGG, n_replicates=R)  # type: ignore[call-arg]
