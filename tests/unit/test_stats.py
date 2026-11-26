"""Tests for project1.stats: stratified resampling, bootstrap CI and paired difference.

All data is synthetic and CPU-only. Replicate counts and tolerances below are test-only values;
the module's own constants are imported, never retyped.
"""

import math
import warnings
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from project1.core.metrics import au_pro, i_auroc
from project1.core.stats import (
    CONFIDENCE_LEVEL,
    DEFAULT_N_REPLICATES,
    MAX_UNDEFINED_FRACTION,
    MIN_STRATUM_SIZE,
    BootstrapCI,
    PairedBootstrapDiff,
    bootstrap_ci,
    paired_bootstrap_diff,
    stratified_resample_indices,
)

R = 200  # test-only replicate count, small for speed


def _labels(n_good, n_defective):
    return np.array([0] * n_good + [1] * n_defective)


def _gaussian_scores(labels, shift, seed):
    """Good ~ N(0, 1); defective ~ N(shift, 1). Test-only generator."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=labels.size) + shift * labels


# ------------------------------------------------------------ stratified_resample_indices


def test_resample_shape_dtype_and_stratum_counts():
    labels = np.array([0, 1, 0, 0, 1, 0, 1, 0, 0, 0])  # 7 good, 3 defective, interleaved
    rows = stratified_resample_indices(labels, 50, seed=3)
    assert rows.shape == (50, labels.size)
    assert rows.dtype == np.int64
    assert ((labels[rows] == 0).sum(axis=1) == 7).all()
    assert ((labels[rows] == 1).sum(axis=1) == 3).all()
    # Row layout: good stratum first, then defective; each index comes from its own stratum.
    assert (labels[rows[:, :7]] == 0).all()
    assert (labels[rows[:, 7:]] == 1).all()


def test_resample_same_seed_identical_other_seed_differs():
    labels = _labels(6, 4)
    a = stratified_resample_indices(labels, 20, seed=7)
    assert np.array_equal(a, stratified_resample_indices(labels, 20, seed=7))
    assert not np.array_equal(a, stratified_resample_indices(labels, 20, seed=8))


def test_resample_follows_the_documented_draw_rule():
    labels = np.array([1, 0, 0, 1, 0])  # good = indices 1, 2, 4; defective = 0, 3
    rng = np.random.default_rng(11)
    good = np.array([1, 2, 4])[rng.integers(0, 3, size=(5, 3))]
    defective = np.array([0, 3])[rng.integers(0, 2, size=(5, 2))]
    expected = np.concatenate([good, defective], axis=1)
    assert np.array_equal(stratified_resample_indices(labels, 5, seed=11), expected)


def test_resample_accepts_boolean_labels():
    rows = stratified_resample_indices(np.array([False, False, True, True]), 3, seed=0)
    assert rows.shape == (3, 4)


# ------------------------------------------------------------------- results and conventions


def test_result_fields_and_frozen():
    labels = _labels(20, 20)
    scores = _gaussian_scores(labels, 1.0, seed=1)
    result = bootstrap_ci(i_auroc, scores, labels, n_replicates=R, seed=5)
    assert isinstance(result, BootstrapCI)
    assert result.estimate == i_auroc(scores, labels)  # metric on the original data
    assert result.lower <= result.estimate <= result.upper
    assert result.confidence_level == CONFIDENCE_LEVEL
    assert (result.n_replicates, result.seed, result.n_undefined) == (R, 5, 0)
    with pytest.raises(FrozenInstanceError):
        result.lower = 0.0  # type: ignore[misc]


def test_defaults_come_from_the_module_constants():
    labels = _labels(5, 5)
    scores = _gaussian_scores(labels, 1.0, seed=2)
    result = bootstrap_ci(lambda d, y: float(d.mean()), scores, labels, seed=0)
    assert result.n_replicates == DEFAULT_N_REPLICATES
    assert result.confidence_level == CONFIDENCE_LEVEL


def test_interval_is_the_percentile_of_the_replicate_values():
    labels = _labels(8, 8)
    scores = _gaussian_scores(labels, 1.0, seed=4)
    rows = stratified_resample_indices(labels, R, seed=9)
    values = np.array([i_auroc(scores[row], labels[row]) for row in rows])
    expected = np.percentile(values, [2.5, 97.5], method="linear")
    result = bootstrap_ci(i_auroc, scores, labels, n_replicates=R, confidence_level=0.95, seed=9)
    assert (result.lower, result.upper) == pytest.approx(tuple(expected))
    narrow = bootstrap_ci(i_auroc, scores, labels, n_replicates=R, confidence_level=0.5, seed=9)
    assert (narrow.lower, narrow.upper) == pytest.approx(
        tuple(np.percentile(values, [25, 75], method="linear"))
    )


def test_same_input_and_seed_give_equal_results():
    labels = _labels(15, 10)
    scores = _gaussian_scores(labels, 1.0, seed=6)
    first = bootstrap_ci(i_auroc, scores, labels, n_replicates=R, seed=1)
    assert first == bootstrap_ci(i_auroc, scores, labels, n_replicates=R, seed=1)
    other = paired_bootstrap_diff(i_auroc, scores, -scores, labels, n_replicates=R, seed=1)
    assert other == paired_bootstrap_diff(i_auroc, scores, -scores, labels, n_replicates=R, seed=1)


def test_seed_is_required():
    labels = _labels(5, 5)
    scores = np.arange(10.0)
    with pytest.raises(TypeError):
        bootstrap_ci(i_auroc, scores, labels)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        paired_bootstrap_diff(i_auroc, scores, scores, labels)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        stratified_resample_indices(labels, 5)  # type: ignore[call-arg]


def test_excludes_zero_is_strict():
    def ci(lower, upper):
        return BootstrapCI(0.0, lower, upper, CONFIDENCE_LEVEL, 1, 0, 0)

    assert ci(0.1, 0.3).excludes_zero
    assert ci(-0.3, -0.1).excludes_zero
    assert not ci(-0.1, 0.3).excludes_zero
    assert not ci(0.0, 0.3).excludes_zero  # 0 on the boundary is not strictly outside
    assert not ci(-0.3, 0.0).excludes_zero
    assert not ci(0.0, 0.0).excludes_zero


# ------------------------------------------------------------------------ calling convention


def test_image_level_example_runs():
    labels = _labels(30, 30)
    scores = _gaussian_scores(labels, 2.0, seed=12)
    result = bootstrap_ci(i_auroc, scores, labels, n_replicates=R, seed=0)
    assert 0.5 < result.lower <= result.upper <= 1.0


def test_pixel_level_example_runs():
    # (maps, masks): 6 good images (empty masks) and 6 defective images with one defect pixel
    # each; the map is high at the defect pixel, so AU-PRO is close to 1. Seed 21.
    rng = np.random.default_rng(21)
    labels = _labels(6, 6)
    maps = rng.random((12, 6, 6))
    masks = np.zeros((12, 6, 6), dtype=bool)
    masks[6:, 2, 3] = True
    maps[6:, 2, 3] += 2.0
    fpr_limit = 0.3  # test-only limit

    def metric(data, y):
        return au_pro(data[0], data[1], fpr_limit)

    result = bootstrap_ci(metric, (maps, masks), labels, n_replicates=50, seed=0)
    assert result.estimate == pytest.approx(au_pro(maps, masks, fpr_limit))
    assert 0.0 <= result.lower <= result.upper <= 1.0


def test_metric_receives_matching_structure_and_labels():
    labels = _labels(4, 4)
    values = np.arange(8.0)
    seen = []

    def metric(data, y):
        assert isinstance(data, tuple)
        assert np.array_equal(data[0], data[1])  # both indexed by the same rows
        seen.append(len(y))
        return 0.0

    bootstrap_ci(metric, (values, values.copy()), labels, n_replicates=5, seed=0)
    assert seen == [8] * (1 + 5)  # the original data, then one call per replicate


# ----------------------------------------------------------------------------------- paired


def test_paired_result_types():
    labels = _labels(20, 20)
    a = _gaussian_scores(labels, 2.0, seed=1)
    b = _gaussian_scores(labels, 1.0, seed=2)
    result = paired_bootstrap_diff(i_auroc, a, b, labels, n_replicates=R, seed=3)
    assert isinstance(result, PairedBootstrapDiff)
    assert result.diff.estimate == pytest.approx(result.a.estimate - result.b.estimate)
    assert result.a.seed == result.b.seed == result.diff.seed == 3
    with pytest.raises(FrozenInstanceError):
        result.a = result.b  # type: ignore[misc]


def test_paired_uses_the_same_rows_for_a_and_b():
    labels = _labels(6, 6)
    index = np.arange(12.0)
    rows = stratified_resample_indices(labels, 30, seed=2)
    calls = []

    def metric(data, y):
        calls.append(tuple(data))
        return float(np.sum(data))

    paired_bootstrap_diff(metric, index, index + 100.0, labels, n_replicates=30, seed=2)
    replicates = calls[2:]  # calls 0 and 1: the originals of A and B
    for r, row in enumerate(rows):
        assert replicates[2 * r] == tuple(index[row])
        assert replicates[2 * r + 1] == tuple(index[row] + 100.0)


def test_identical_configurations_give_a_zero_difference():
    labels = _labels(10, 10)
    scores = _gaussian_scores(labels, 1.0, seed=8)
    result = paired_bootstrap_diff(i_auroc, scores, scores, labels, n_replicates=R, seed=0)
    assert result.diff.lower == result.diff.upper == 0.0
    assert not result.diff.excludes_zero


def test_clear_difference_excludes_zero():
    # Seeds 1, 2: A separates the classes by 3 sd, B by 0.3 sd, 60 good + 60 defective images.
    labels = _labels(60, 60)
    a = _gaussian_scores(labels, 3.0, seed=1)
    b = _gaussian_scores(labels, 0.3, seed=2)
    result = paired_bootstrap_diff(i_auroc, a, b, labels, n_replicates=R, seed=0)
    assert result.diff.excludes_zero
    assert result.diff.lower > 0


def test_same_distribution_contains_zero_and_is_centred():
    # Seeds 3, 4: independent draws of the same distribution (shift 1), 100 + 100 images.
    # The centre of the interval is within 0.1 of 0 (the sampling sd of an AUROC difference
    # at this size is about 0.04, so 0.1 is a loose test-only tolerance).
    labels = _labels(100, 100)
    a = _gaussian_scores(labels, 1.0, seed=3)
    b = _gaussian_scores(labels, 1.0, seed=4)
    result = paired_bootstrap_diff(i_auroc, a, b, labels, n_replicates=R, seed=0)
    assert not result.diff.excludes_zero
    assert abs((result.diff.lower + result.diff.upper) / 2) < 0.1


def test_single_metric_interval_contains_the_true_value():
    # Seed 5: good ~ N(0, 1), defective ~ N(1, 1): true AUROC = Phi(1 / sqrt(2)).
    true_auroc = 0.5 * (1 + math.erf(0.5))
    labels = _labels(300, 300)
    scores = _gaussian_scores(labels, 1.0, seed=5)
    result = bootstrap_ci(i_auroc, scores, labels, n_replicates=R, seed=0)
    assert result.lower <= true_auroc <= result.upper


def test_two_good_and_two_defective_images_give_a_finite_interval():
    labels = _labels(2, 2)
    assert MIN_STRATUM_SIZE <= 2
    scores = np.array([0.1, 0.4, 0.3, 0.9])
    result = bootstrap_ci(i_auroc, scores, labels, n_replicates=R, seed=0)
    assert np.isfinite([result.estimate, result.lower, result.upper]).all()
    paired = paired_bootstrap_diff(i_auroc, scores, 1 - scores, labels, n_replicates=R, seed=0)
    assert np.isfinite([paired.diff.lower, paired.diff.upper]).all()


# -------------------------------------------------------------------------- invalid input


def _call_all(labels, scores=None, **kwargs):
    """Run each public function with ``labels``; ``kwargs`` override n_replicates etc."""
    scores = np.arange(len(labels), dtype=float) if scores is None else scores
    n = kwargs.pop("n_replicates", 5)
    stratified_resample_indices(labels, n, seed=0)
    bootstrap_ci(i_auroc, scores, labels, n_replicates=n, seed=0, **kwargs)
    paired_bootstrap_diff(i_auroc, scores, scores, labels, n_replicates=n, seed=0, **kwargs)


@pytest.mark.parametrize(
    ("labels", "stratum"),
    [
        ([0] + [1] * 5, "good"),
        ([0] * 5 + [1], "defective"),
        ([1] * 6, "good"),
        ([0] * 6, "defective"),
    ],
)
def test_stratum_too_small_names_the_stratum(labels, stratum):
    with pytest.raises(ValueError, match=rf"labels.*{stratum}"):
        stratified_resample_indices(labels, 5, seed=0)
    scores = np.arange(len(labels), dtype=float)
    with pytest.raises(ValueError, match=rf"labels.*{stratum}"):
        bootstrap_ci(i_auroc, scores, labels, n_replicates=5, seed=0)


def test_labels_outside_zero_one():
    with pytest.raises(ValueError, match="labels"):
        stratified_resample_indices([0, 1, 2, 1], 5, seed=0)
    with pytest.raises(ValueError, match="labels"):
        bootstrap_ci(i_auroc, np.arange(4.0), [0, 1, 2, 1], n_replicates=5, seed=0)


def test_length_mismatch_names_the_data_argument():
    labels = _labels(5, 5)
    with pytest.raises(ValueError, match="data must"):
        bootstrap_ci(i_auroc, np.arange(9.0), labels, n_replicates=5, seed=0)
    with pytest.raises(ValueError, match="data must"):
        bootstrap_ci(i_auroc, (np.arange(10.0), np.arange(9.0)), labels, n_replicates=5, seed=0)
    with pytest.raises(ValueError, match="data_a must"):
        paired_bootstrap_diff(i_auroc, np.arange(9.0), np.arange(10.0), labels, seed=0)
    with pytest.raises(ValueError, match="data_b must"):
        paired_bootstrap_diff(i_auroc, np.arange(10.0), np.arange(9.0), labels, seed=0)


@pytest.mark.parametrize("n_replicates", [0, -1])
def test_n_replicates_below_one(n_replicates):
    with pytest.raises(ValueError, match="n_replicates"):
        _call_all(_labels(5, 5), n_replicates=n_replicates)


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5, float("nan")])
def test_confidence_level_outside_open_unit_interval(level):
    with pytest.raises(ValueError, match="confidence_level"):
        bootstrap_ci(i_auroc, np.arange(10.0), _labels(5, 5), confidence_level=level, seed=0)
    with pytest.raises(ValueError, match="confidence_level"):
        paired_bootstrap_diff(
            i_auroc, np.arange(10.0), np.arange(10.0), _labels(5, 5), confidence_level=level, seed=0
        )


def test_seed_must_be_an_integer():
    with pytest.raises(ValueError, match="seed"):
        stratified_resample_indices(_labels(5, 5), 5, seed=None)  # type: ignore[arg-type]


# --------------------------------------------------------------------- undefined replicates


def _nan_by_marker(periods):
    """Metric returning NaN on replicates 0, p, 2p, ... where p = ``periods[marker]``.

    The marker is the value of the first selected element (the data is constant, so it
    identifies the configuration). The first call per marker is the original data (finite); the
    k-th call after it is replicate k - 1. Otherwise the metric returns the marker.
    """
    calls = {}

    def metric(data, y):
        marker = int(np.ravel(data)[0])
        k = calls.get(marker, 0)
        calls[marker] = k + 1
        if k >= 1 and (k - 1) % periods[marker] == 0:
            return float("nan")
        return float(marker)

    return metric


def test_undefined_replicates_are_counted_and_excluded():
    n = 100
    # Every 5th replicate is NaN: 20 of 100, above MAX_UNDEFINED_FRACTION, so a warning is issued.
    assert 20 / n > MAX_UNDEFINED_FRACTION
    metric = _nan_by_marker({0: 5})
    with pytest.warns(RuntimeWarning, match="undefined"):
        result = bootstrap_ci(metric, np.zeros(10), _labels(5, 5), n_replicates=n, seed=0)
    assert result.n_undefined == 20
    assert result.n_replicates == n
    assert result.lower == result.upper == result.estimate == 0.0  # the finite values are all 0


def test_no_warning_at_or_below_the_threshold():
    n = 100
    # NaN on replicates 0, 20, ..., 80: 5 of 100 = 0.05, not above MAX_UNDEFINED_FRACTION.
    assert 5 / n <= MAX_UNDEFINED_FRACTION
    metric = _nan_by_marker({0: 20})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = bootstrap_ci(metric, np.zeros(10), _labels(5, 5), n_replicates=n, seed=0)
    assert result.n_undefined == 5


def test_infinite_values_are_undefined_too():
    with pytest.raises(ValueError, match="every bootstrap replicate"):
        bootstrap_ci(lambda d, y: float("inf"), np.zeros(10), _labels(5, 5), n_replicates=5, seed=0)


def test_every_replicate_undefined_raises():
    with pytest.raises(ValueError, match="every bootstrap replicate"):
        bootstrap_ci(lambda d, y: float("nan"), np.zeros(10), _labels(5, 5), n_replicates=5, seed=0)


def test_paired_difference_counts_undefined_in_a_or_b():
    n = 100
    # A (all zeros) is NaN on replicates 0, 5, 10, ... (20); B (all ones) on 0, 4, 8, ... (25).
    # Replicates where A or B is NaN: multiples of 5 or of 4 below 100 = 20 + 25 - 5 (multiples
    # of 20) = 40.
    metric = _nan_by_marker({0: 5, 1: 4})
    with pytest.warns(RuntimeWarning):
        result = paired_bootstrap_diff(
            metric, np.zeros(10), np.ones(10), _labels(5, 5), n_replicates=n, seed=0
        )
    assert (result.a.n_undefined, result.b.n_undefined, result.diff.n_undefined) == (20, 25, 40)
    assert result.diff.lower == result.diff.upper == -1.0  # 0 - 1 on every defined replicate


def test_value_error_from_the_metric_is_not_caught():
    def metric(data, y):
        raise ValueError("raised by the metric")

    with pytest.raises(ValueError, match="raised by the metric"):
        bootstrap_ci(metric, np.zeros(10), _labels(5, 5), n_replicates=5, seed=0)
    with pytest.raises(ValueError, match="raised by the metric"):
        paired_bootstrap_diff(metric, np.zeros(10), np.zeros(10), _labels(5, 5), seed=0)
