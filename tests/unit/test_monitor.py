"""``score_drift`` (PSI) against hand-computed values."""

import math

import pytest

from project1.pipeline.monitor import score_drift


def test_same_sample_is_zero():
    assert score_drift([1, 2, 3, 4], [1, 2, 3, 4], n_bins=2) == 0.0


def test_two_bins_by_hand():
    # ref [1, 2, 3, 4], 2 bins: inner edge = median 2.5 -> ref proportions [0.5, 0.5].
    # new [1, 1, 1, 4] -> [0.75, 0.25].
    # PSI = (0.75 - 0.5) ln(0.75 / 0.5) + (0.25 - 0.5) ln(0.25 / 0.5)
    #     = 0.25 ln 1.5 + 0.25 ln 2 = 0.25 ln 3 = 0.274653...
    assert score_drift([1, 2, 3, 4], [1, 1, 1, 4], n_bins=2) == pytest.approx(0.25 * math.log(3))


def test_value_on_an_edge_goes_to_the_lower_bin():
    # edge 2.5; new [2.5, 2.5, 4, 4] -> [0.5, 0.5] = ref proportions -> PSI 0
    assert score_drift([1, 2, 3, 4], [2.5, 2.5, 4, 4], n_bins=2) == 0.0


def test_empty_bin_is_clipped_at_eps():
    # new all in the upper bin: [0, 1] -> clipped [1e-4, 1].
    # PSI = (1e-4 - 0.5) ln(1e-4 / 0.5) + (1 - 0.5) ln(1 / 0.5)
    expected = (1e-4 - 0.5) * math.log(1e-4 / 0.5) + 0.5 * math.log(2)
    assert score_drift([1, 2, 3, 4], [9, 9], n_bins=2) == pytest.approx(expected)


def test_four_bins_by_hand():
    # ref 0..7 (8 values), quartile edges 1.75, 3.5, 5.25 -> ref [2, 2, 2, 2] / 8 = 0.25 each.
    # new [0, 0, 0, 0, 4, 5, 6, 7] -> bins [4, 0, 2, 2] / 8 = [0.5, 0 -> 1e-4, 0.25, 0.25].
    expected = (0.5 - 0.25) * math.log(0.5 / 0.25) + (1e-4 - 0.25) * math.log(1e-4 / 0.25)
    assert score_drift(range(8), [0, 0, 0, 0, 4, 5, 6, 7], n_bins=4) == pytest.approx(expected)


def test_ties_in_ref_merge_edges():
    # ref all equal: every quantile edge is 1.0 -> one edge, two bins: ref [1, 0 -> 1e-4]
    # new [2, 2] -> [0 -> 1e-4, 1]; symmetric: PSI = 2 * (1 - 1e-4) * ln(1 / 1e-4)
    expected = 2 * (1 - 1e-4) * math.log(1 / 1e-4)
    assert score_drift([1, 1, 1, 1], [2, 2], n_bins=4) == pytest.approx(expected)


@pytest.mark.parametrize(
    "args",
    [([], [1]), ([1], []), ([1, float("nan")], [1]), ([1, 2], [1], 1), ([1, 2], [1], 4, 0.0)],
)
def test_invalid_input(args):
    with pytest.raises(ValueError):
        score_drift(*args)
