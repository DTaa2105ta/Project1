"""Tests for project1.metrics.image_level: known answers and hand-computed small cases."""

import numpy as np
import pytest

from project1.metrics.image_level import FnrAtFpr, fnr_at_fpr, i_auroc

# FPR target used where a test needs "a" target. Test-only value, not the frozen protocol.
TARGET = 0.05


def _brute_force_auroc(scores, labels):
    """P(defective > good) + 0.5 P(tie), by comparing every pair."""
    s, y = np.asarray(scores, float), np.asarray(labels)
    pos, neg = s[y == 1], s[y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (pos.size * neg.size)


# ---------------------------------------------------------------- known answers


def test_perfect_separation():
    goods = np.linspace(0.01, 0.20, 20)  # 20 goods: FPR 0.05 is hit exactly (1 good flagged)
    defects = [0.5, 0.6, 0.7, 0.8, 0.9]
    scores = np.concatenate([goods, defects])
    labels = [0] * 20 + [1] * 5
    assert i_auroc(scores, labels) == 1.0
    result = fnr_at_fpr(scores, labels, TARGET)
    assert result.fnr == 0.0
    assert result.fpr == 0.05  # flagged good: the top one (0.20)
    assert result.threshold == pytest.approx(0.20)


def test_fully_reversed():
    # 10 goods with scores 11..20, 5 defectives with scores 1..5: every defective is below
    # every good. Target 0.05 is unreachable with 10 goods -> FPR 0, nothing flagged, FNR 1.
    scores = list(range(11, 21)) + list(range(1, 6))
    labels = [0] * 10 + [1] * 5
    assert i_auroc(scores, labels) == 0.0
    result = fnr_at_fpr(scores, labels, TARGET)
    assert (result.fnr, result.fpr) == (1.0, 0.0)


def test_all_scores_equal():
    scores = [3.0] * 7
    labels = [0, 0, 0, 0, 1, 1, 1]
    assert i_auroc(scores, labels) == 0.5
    # A tie never splits: either all images are flagged or none. At target 0.5 none are (FPR 0),
    # so the 3 defectives are all missed.
    result = fnr_at_fpr(scores, labels, 0.5)
    assert (result.fnr, result.fpr) == (1.0, 0.0)
    assert result.threshold > 3.0


def test_random_scores_are_near_chance():
    rng = np.random.default_rng(1234)
    scores = rng.normal(size=4000)
    labels = rng.permutation([0] * 2000 + [1] * 2000)
    # Standard error of the AUROC here is about 0.009; 0.03 is > 3 SE and the seed is fixed.
    assert i_auroc(scores, labels) == pytest.approx(0.5, abs=0.03)
    result = fnr_at_fpr(scores, labels, 0.1)
    assert result.fpr <= 0.1
    assert result.fnr == pytest.approx(0.9, abs=0.05)  # chance: FNR ~ 1 - FPR


# ---------------------------------------------------------------- hand-computed cases


def test_hand_case_no_ties():
    # scores [0.1, 0.4, 0.35, 0.8], labels [0, 0, 1, 1]. Goods: 0.1, 0.4. Defectives: 0.35, 0.8.
    # AUROC pairs (defective > good): 0.35>0.1 yes, 0.35>0.4 no, 0.8>0.1 yes, 0.8>0.4 yes = 3/4.
    # Target 0.5, 2 goods: k_max = 1, flag the top good (0.4): threshold 0.4, FPR 1/2.
    # Defectives below 0.4: 0.35 -> FNR 1/2.
    scores, labels = [0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]
    assert i_auroc(scores, labels) == 0.75
    assert fnr_at_fpr(scores, labels, 0.5) == FnrAtFpr(fnr=0.5, fpr=0.5, threshold=0.4)


def test_hand_case_ties_across_classes():
    # goods [1, 2, 2], defectives [2, 3].
    # AUROC: defective 2 vs goods 1 (win 1), 2 (tie 0.5), 2 (tie 0.5) = 2;
    #        defective 3 vs all three goods = 3; total 5 of 6 pairs = 5/6.
    # Target 1/3, 3 goods: k_max = 1 but the two goods at 2 are tied, so none is flagged:
    # FPR 0, threshold just above 2. Defective 2 is below it (missed, it ties with a good),
    # defective 3 is flagged: FNR 1/2.
    scores, labels = [1, 2, 2, 2, 3], [0, 0, 0, 1, 1]
    assert i_auroc(scores, labels) == pytest.approx(5 / 6)
    result = fnr_at_fpr(scores, labels, 1 / 3)
    assert (result.fnr, result.fpr) == (0.5, 0.0)
    assert result.threshold == np.nextafter(2.0, np.inf)


def test_hand_case_tie_straddles_the_target():
    # goods [1, 2, 2, 3], defectives [0.5, 2.5, 4].
    # AUROC: defective 0.5 beats no good = 0; 2.5 beats 1, 2, 2 = 3; 4 beats all = 4;
    #        7 of 12 pairs = 7/12.
    # Target 0.5, 4 goods: k_max = 2, but flagging {3, 2} would split the tie at 2, so only {3}
    # is flagged: threshold 3, achieved FPR 1/4 (below the target). Defectives below 3: 0.5 and
    # 2.5 -> FNR 2/3.
    scores = [1, 2, 2, 3, 0.5, 2.5, 4]
    labels = [0, 0, 0, 0, 1, 1, 1]
    assert i_auroc(scores, labels) == pytest.approx(7 / 12)
    assert fnr_at_fpr(scores, labels, 0.5) == FnrAtFpr(fnr=2 / 3, fpr=0.25, threshold=3.0)


def test_unreachable_target_returns_the_conservative_point():
    # 10 goods 1..10, defectives [5.5, 11, 12], target 0.05: steps are 0.1, so FPR 0 is used
    # (threshold just above 10). Defectives below it: 5.5 -> FNR 1/3.
    scores = list(range(1, 11)) + [5.5, 11, 12]
    labels = [0] * 10 + [1] * 3
    result = fnr_at_fpr(scores, labels, 0.05)
    assert result.fpr == 0.0 < 0.05
    assert result.fnr == pytest.approx(1 / 3)
    assert result.threshold == np.nextafter(10.0, np.inf)


def test_target_zero_flags_no_good_image():
    # goods [1, 2, 3], defectives [0.5, 4]: threshold just above 3; 0.5 missed -> FNR 1/2.
    scores, labels = [1, 2, 3, 0.5, 4], [0, 0, 0, 1, 1]
    result = fnr_at_fpr(scores, labels, 0.0)
    assert (result.fnr, result.fpr) == (0.5, 0.0)
    goods = np.array([1, 2, 3])
    assert not np.any(goods >= result.threshold)


def test_target_one_flags_everything_down_to_the_lowest_good():
    # goods [1, 2, 3], defectives [0.5, 4]: threshold 1 (lowest good); 0.5 missed -> FNR 1/2.
    scores, labels = [1, 2, 3, 0.5, 4], [0, 0, 0, 1, 1]
    assert fnr_at_fpr(scores, labels, 1.0) == FnrAtFpr(fnr=0.5, fpr=1.0, threshold=1.0)


# ---------------------------------------------------------------- invariance and cross-checks


def _mixed_sample():
    rng = np.random.default_rng(7)
    scores = np.round(rng.normal(size=60) + np.r_[np.zeros(40), np.ones(20)], 1)  # many ties
    labels = np.r_[np.zeros(40, int), np.ones(20, int)]
    return scores, labels


def test_auroc_matches_pairwise_definition():
    scores, labels = _mixed_sample()
    assert i_auroc(scores, labels) == pytest.approx(_brute_force_auroc(scores, labels))


def test_lists_and_arrays_give_identical_results():
    scores, labels = _mixed_sample()
    assert i_auroc(scores.tolist(), labels.tolist()) == i_auroc(scores, labels)
    assert fnr_at_fpr(scores.tolist(), labels.tolist(), 0.1) == fnr_at_fpr(scores, labels, 0.1)


def test_result_does_not_depend_on_image_order():
    scores, labels = _mixed_sample()
    order = np.random.default_rng(99).permutation(scores.size)
    assert i_auroc(scores[order], labels[order]) == i_auroc(scores, labels)
    for target in (0.0, 0.05, 0.25, 1.0):
        assert fnr_at_fpr(scores[order], labels[order], target) == fnr_at_fpr(
            scores, labels, target
        )


def test_fnr_decreases_when_more_false_alarms_are_allowed():
    scores, labels = _mixed_sample()
    fnrs = [fnr_at_fpr(scores, labels, t).fnr for t in (0.0, 0.1, 0.3, 0.6, 1.0)]
    assert fnrs == sorted(fnrs, reverse=True)


# ---------------------------------------------------------------- invalid input


@pytest.mark.parametrize("metric", [i_auroc, lambda s, y: fnr_at_fpr(s, y, 0.1)])
@pytest.mark.parametrize(
    ("scores", "labels", "fragment"),
    [
        ([0.1, 0.2, 0.3], [0, 0, 0], "both classes"),
        ([0.1, 0.2, 0.3], [1, 1, 1], "both classes"),
        ([], [], "empty"),
        ([0.1, 0.2, 0.3], [0, 1], "same length"),
        ([0.1, float("nan"), 0.3], [0, 1, 1], "finite"),
        ([0.1, float("inf"), 0.3], [0, 1, 1], "finite"),
        ([0.1, 0.2, 0.3], [0, 1, 2], "labels"),
        ([0.1, 0.2, 0.3], [0, 1, -1], "labels"),
    ],
)
def test_invalid_input_raises_value_error(metric, scores, labels, fragment):
    with pytest.raises(ValueError, match=fragment):
        metric(scores, labels)


@pytest.mark.parametrize("target", [-0.01, 1.01, float("nan"), float("inf")])
def test_fpr_target_outside_unit_interval(target):
    with pytest.raises(ValueError, match="fpr_target"):
        fnr_at_fpr([0.1, 0.9], [0, 1], target)
