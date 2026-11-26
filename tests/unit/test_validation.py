"""Tests for project1.validation: every rejected input names its parameter."""

import numpy as np
import pytest

from project1.core.validation import (
    as_label_array,
    as_score_array,
    check_maps_and_masks,
    check_positive_rate,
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


# --- check_positive_rate and check_maps_and_masks (task #10) ---------------------------------


def test_positive_rate_accepts_open_zero_closed_one():
    assert check_positive_rate(0.05, "x") == 0.05
    assert check_positive_rate(1, "x") == 1.0
    assert check_positive_rate(np.float32(0.5), "x") == 0.5


@pytest.mark.parametrize("bad", [0, 0.0, -0.1, 1.5, float("nan"), float("inf"), True, None, "0.1"])
def test_positive_rate_rejects_others_and_names_the_parameter(bad):
    with pytest.raises(ValueError, match="fpr_limit"):
        check_positive_rate(bad, "fpr_limit")


def test_maps_and_masks_returns_bool_masks_and_keeps_float32():
    maps = np.zeros((2, 3, 4), dtype=np.float32)
    masks = np.zeros((2, 3, 4), dtype=np.uint8)
    masks[0, 1, 1] = 1
    out_maps, out_masks = check_maps_and_masks(maps, masks)
    assert out_maps.dtype == np.float32
    assert out_masks.dtype == bool
    assert out_masks.sum() == 1


def test_maps_and_masks_widens_float16_and_accepts_bool_masks():
    maps = np.zeros((1, 2, 2), dtype=np.float16)
    masks = np.zeros((1, 2, 2), dtype=bool)
    out_maps, out_masks = check_maps_and_masks(maps, masks)
    assert out_maps.dtype == np.float32
    assert out_masks is masks


def test_maps_and_masks_rejects_bad_input_naming_the_argument():
    maps = np.zeros((1, 2, 2))
    masks = np.zeros((1, 2, 2), dtype=int)
    with pytest.raises(ValueError, match="my_maps"):
        check_maps_and_masks(maps[0], masks, maps_name="my_maps")
    with pytest.raises(ValueError, match="my_masks"):
        check_maps_and_masks(maps, masks[:, :1], masks_name="my_masks")
    bad = masks.copy()
    bad[0, 0, 0] = 3
    with pytest.raises(ValueError, match="my_masks"):
        check_maps_and_masks(maps, bad, masks_name="my_masks")
    nan_maps = maps.copy()
    nan_maps[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="my_maps"):
        check_maps_and_masks(nan_maps, masks, maps_name="my_maps")
    with pytest.raises(ValueError, match="my_masks"):
        check_maps_and_masks(maps, masks.astype(str), masks_name="my_masks")
