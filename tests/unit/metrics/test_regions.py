"""Tests for project1.metrics.regions; counts derived by hand from small masks."""

import numpy as np
import pytest

from project1.core.metrics.regions import CONNECTIVITY, label_regions


def test_connectivity_is_eight():
    assert CONNECTIVITY == 8


def test_empty_mask_has_no_region():
    labels, count = label_regions(np.zeros((3, 4), dtype=int))
    assert count == 0
    assert labels.shape == (3, 4)
    assert not labels.any()


def test_diagonal_neighbours_are_one_region():
    # (0,0) and (1,1) touch at a corner: one region of 2 pixels; (2,3) is alone.
    mask = np.zeros((3, 4), dtype=int)
    mask[0, 0] = mask[1, 1] = mask[2, 3] = 1
    labels, count = label_regions(mask)
    assert count == 2
    assert labels[0, 0] == labels[1, 1] != labels[2, 3]
    assert sorted(np.bincount(labels.ravel())[1:]) == [1, 2]


def test_pixels_two_apart_are_separate_regions():
    labels, count = label_regions(np.array([[1, 0, 1]]))
    assert count == 2
    assert labels[0, 0] != labels[0, 2]


def test_bool_and_int_masks_agree_and_labels_cover_exactly_the_mask():
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:3, 1:3] = True
    mask[4, 4] = True
    labels_bool, count_bool = label_regions(mask)
    labels_int, count_int = label_regions(mask.astype(np.uint8))
    assert count_bool == count_int == 2
    assert np.array_equal(labels_bool, labels_int)
    assert np.array_equal(labels_bool > 0, mask)


def test_non_2d_mask_raises():
    with pytest.raises(ValueError, match="2-D"):
        label_regions(np.zeros((2, 3, 3)))
