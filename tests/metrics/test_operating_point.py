"""Tests for project1.metrics.operating_point; expected values derived by hand in comments."""

import numpy as np
import pytest

from project1.core.metrics.operating_point import OperatingPoint, threshold_at_fpr


def test_exact_target_is_hit():
    # 20 distinct goods 1..20, target 0.05: k_max = 1, only the top good (20) may be flagged.
    point = threshold_at_fpr(np.arange(1.0, 21.0), 0.05)
    assert point == OperatingPoint(threshold=20.0, fpr=0.05)


def test_unreachable_target_gives_fpr_zero():
    # 10 goods: achievable FPR steps are 0.1, so target 0.05 -> k_max = 0 -> FPR 0.
    # Threshold = next float above the highest good (10), so no good has score >= threshold.
    point = threshold_at_fpr(np.arange(1.0, 11.0), 0.05)
    assert point.fpr == 0.0
    assert point.threshold == np.nextafter(10.0, np.inf)
    assert point.threshold > 10.0


def test_target_zero_flags_no_good():
    point = threshold_at_fpr([3.0, 1.0, 2.0], 0.0)
    assert point.fpr == 0.0
    assert point.threshold > 3.0


def test_target_one_flags_every_good():
    point = threshold_at_fpr([3.0, 1.0, 2.0], 1.0)
    assert point == OperatingPoint(threshold=1.0, fpr=1.0)


def test_tie_straddling_the_target_flips_together():
    # goods [3, 2, 2, 1], target 0.5 -> k_max = 2. The two 2s straddle the limit (flagging both
    # gives 3 flagged = 0.75; flagging one would split the tie). They stay unflagged:
    # flagged = {3}, threshold 3, FPR 1/4.
    point = threshold_at_fpr([2.0, 3.0, 1.0, 2.0], 0.5)
    assert point == OperatingPoint(threshold=3.0, fpr=0.25)


def test_tie_group_that_fits_is_flagged_whole():
    # goods [3, 2, 2, 1], target 0.75 -> k_max = 3: {3, 2, 2} flagged, threshold 2, FPR 3/4.
    point = threshold_at_fpr([2.0, 3.0, 1.0, 2.0], 0.75)
    assert point == OperatingPoint(threshold=2.0, fpr=0.75)


def test_all_goods_tied_and_target_below_one():
    # Four equal goods: any threshold flags all or none. Target 0.5 -> none.
    point = threshold_at_fpr([5.0] * 4, 0.5)
    assert point.fpr == 0.0
    assert point.threshold > 5.0


def test_float_noise_in_target_times_n_does_not_lose_a_step():
    # 0.29 * 100 = 28.999999999999996 in floating point; the intended k_max is 29.
    # Goods 0..99: the top 29 are 71..99, so threshold 71, FPR 0.29.
    point = threshold_at_fpr(np.arange(100.0), 0.29)
    assert point.threshold == 71.0
    assert point.fpr == 0.29


def test_achieved_fpr_never_exceeds_target_and_matches_threshold():
    rng = np.random.default_rng(0)
    goods = np.round(rng.normal(size=57), 1)  # rounding creates many ties
    for target in (0.0, 0.01, 0.05, 0.1, 0.33, 0.5, 0.9, 1.0):
        point = threshold_at_fpr(goods, target)
        assert point.fpr <= target
        assert point.fpr == np.count_nonzero(goods >= point.threshold) / goods.size


def test_input_order_and_container_do_not_matter():
    goods = [0.3, 0.9, 0.1, 0.9, 0.5, 0.2, 0.7, 0.4, 0.6, 0.8]
    expected = threshold_at_fpr(goods, 0.2)
    assert threshold_at_fpr(np.array(goods)[::-1], 0.2) == expected
    assert threshold_at_fpr(sorted(goods), 0.2) == expected


@pytest.mark.parametrize("target", [-0.1, 1.1, float("nan")])
def test_invalid_target(target):
    with pytest.raises(ValueError, match="fpr_target"):
        threshold_at_fpr([1.0, 2.0], target)


@pytest.mark.parametrize("bad", [[], [1.0, float("nan")], [[1.0, 2.0]]])
def test_invalid_good_scores(bad):
    with pytest.raises(ValueError, match="good_scores"):
        threshold_at_fpr(bad, 0.5)


def test_other_scores_lower_the_threshold_but_not_the_fpr():
    # goods [1, 2, 3], target 1/3: the top good (3) is flagged, FPR 1/3. With a defective at 2.5
    # the lowest threshold with that FPR is 2.5 (the smallest observed score above good 2).
    assert threshold_at_fpr([1.0, 2.0, 3.0], 1 / 3) == OperatingPoint(3.0, 1 / 3)
    assert threshold_at_fpr([1.0, 2.0, 3.0], 1 / 3, other_scores=[2.5, 0.1]) == OperatingPoint(
        2.5, 1 / 3
    )


def test_other_scores_at_fpr_zero_and_one():
    # FPR 0: smallest observed score above the highest good (3) is the defective at 3.5.
    assert threshold_at_fpr([1.0, 2.0, 3.0], 0.0, other_scores=[3.5, 9.0]) == OperatingPoint(
        3.5, 0.0
    )
    # FPR 0 with every defective below the goods: nothing can be flagged -> next float above 3.
    point = threshold_at_fpr([1.0, 2.0, 3.0], 0.0, other_scores=[0.5])
    assert point == OperatingPoint(float(np.nextafter(3.0, np.inf)), 0.0)
    # FPR 1: everything flagged, threshold is the lowest observed score.
    assert threshold_at_fpr([1.0, 2.0, 3.0], 1.0, other_scores=[0.5]) == OperatingPoint(0.5, 1.0)


def test_invalid_other_scores():
    with pytest.raises(ValueError, match="other_scores"):
        threshold_at_fpr([1.0, 2.0], 0.5, other_scores=[float("nan")])
