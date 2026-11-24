"""Tests for project1.validation: every rejected input names its parameter."""

import numpy as np
import pytest

from project1.validation import (
    as_label_array,
    as_score_array,
    check_rate,
    check_scores_labels,
)


def test_scores_become_float64_1d():
    arr = as_score_array([1, 2, 3])
    assert arr.dtype == np.float64
    assert arr.tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    ("bad", "fragment"),
    [
        ([], "empty"),
        ([[1.0, 2.0]], "1-D"),
        (3.0, "1-D"),
        ([1.0, float("nan")], "finite"),
        ([1.0, float("inf")], "finite"),
        ([1.0, -float("inf")], "finite"),
        (["a", "b"], "numeric"),
    ],
)
def test_bad_scores_name_the_parameter(bad, fragment):
    with pytest.raises(ValueError, match=fragment) as err:
        as_score_array(bad, "my_scores")
    assert "my_scores" in str(err.value)


def test_labels_accept_ints_bools_and_integral_floats():
    assert as_label_array([0, 1, 1]).tolist() == [0, 1, 1]
    assert as_label_array([False, True]).tolist() == [0, 1]
    assert as_label_array([0.0, 1.0]).tolist() == [0, 1]


@pytest.mark.parametrize(
    "bad", [[0, 2], [-1, 1], [0.5, 1], [0, float("nan")], [], [[0, 1]], ["good", "bad"]]
)
def test_bad_labels_name_the_parameter(bad):
    with pytest.raises(ValueError, match="my_labels"):
        as_label_array(bad, "my_labels")


def test_length_mismatch():
    with pytest.raises(ValueError, match="same length.*3 and 2"):
        check_scores_labels([1.0, 2.0, 3.0], [0, 1])


@pytest.mark.parametrize(("labels", "present"), [([0, 0, 0], "good"), ([1, 1], "defective")])
def test_one_class_is_rejected(labels, present):
    with pytest.raises(ValueError, match=f"both classes.*{present}"):
        check_scores_labels([0.1] * len(labels), labels)


def test_check_scores_labels_returns_clean_arrays():
    s, y = check_scores_labels([1, 2, 3], [True, False, True])
    assert s.dtype == np.float64
    assert y.tolist() == [1, 0, 1]


@pytest.mark.parametrize("value", [0, 0.0, 0.05, 1, 1.0, np.float32(0.5), np.int64(1)])
def test_rate_accepts_values_in_range(value):
    assert check_rate(value, "r") == float(value)


@pytest.mark.parametrize("value", [-0.01, 1.01, 2, float("nan"), float("inf"), True, "0.5", None])
def test_rate_rejects_everything_else(value):
    with pytest.raises(ValueError, match="fpr_target"):
        check_rate(value, "fpr_target")
