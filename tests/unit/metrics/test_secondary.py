"""Tests for project1.metrics.secondary; expected values derived by hand in comments."""

import math
from pathlib import Path

import numpy as np
import pytest

import project1.core.metrics as metrics
from project1.core.config import load_config
from project1.core.metrics.secondary import (
    PATCH_SIZE,
    SIZE_BIN_EDGES,
    RecallAtTarget,
    RecallBySize,
    SizeGroup,
    p_ap,
    pixel_threshold_at_fpr,
    recall_by_size,
    recall_by_size_at_targets,
)

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "round0.yaml"


def _square(size: int, top: int, left: int, side: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[top : top + side, left : left + side] = 1
    return mask


# --- exports --------------------------------------------------------------------------------


def test_names_are_exported_from_the_package():
    names = {
        "p_ap",
        "recall_by_size",
        "pixel_threshold_at_fpr",
        "recall_by_size_at_targets",
        "RecallBySize",
        "SizeGroup",
    }
    assert names <= set(metrics.__all__)
    for name in names:
        assert hasattr(metrics, name)


# --- P-AP -----------------------------------------------------------------------------------


def test_p_ap_pooled_differs_from_mean_of_per_image():
    # Image A scores [0.6, 0.2], mask [1, 0]: per-image AP = 1.
    # Image B scores [0.9, 0.5], mask [0, 1]: per-image AP = 1/2 (positive ranked second).
    # Mean of per-image = 0.75.
    # Pooled, descending: 0.9 N, 0.6 P, 0.5 P, 0.2 N. Recall steps of 1/2 at precision 1/2
    # (rank 2) and 2/3 (rank 3): AP = 0.5 * 1/2 + 0.5 * 2/3 = 7/12.
    maps = np.array([[[0.6, 0.2]], [[0.9, 0.5]]])
    masks = np.array([[[1, 0]], [[0, 1]]])
    assert p_ap(maps, masks) == pytest.approx(7 / 12)
    assert p_ap(maps, masks) != pytest.approx(0.75)


def test_p_ap_counts_good_images():
    # Defect image [0.6, 0.2] mask [1, 0] alone: AP = 1. With a good image scoring [0.9, 0.1]
    # the pooled ranking is 0.9 N, 0.6 P, ...: the only positive has precision 1/2, so AP = 0.5.
    masks = np.array([[[1, 0]], [[0, 0]]])
    assert p_ap([[[0.6, 0.2]]], [[[1, 0]]]) == pytest.approx(1.0)
    assert p_ap([[[0.6, 0.2]], [[0.9, 0.1]]], masks) == pytest.approx(0.5)


def test_p_ap_tied_scores_form_one_threshold():
    # One threshold flags all 4 pixels: precision 1/4 at recall 1, so AP = 1/4.
    assert p_ap(np.ones((1, 2, 2)), [[[1, 0], [0, 0]]]) == pytest.approx(0.25)


def test_p_ap_ignores_image_order():
    maps = np.array([[[0.6, 0.2]], [[0.9, 0.5]], [[0.3, 0.8]]])
    masks = np.array([[[1, 0]], [[0, 1]], [[0, 0]]])
    assert p_ap(maps, masks) == pytest.approx(p_ap(maps[::-1], masks[::-1]))


def test_p_ap_masks_without_defect_raise():
    with pytest.raises(ValueError, match="no defect pixel"):
        p_ap(np.zeros((2, 3, 3)), np.zeros((2, 3, 3)))


# --- pixel threshold ------------------------------------------------------------------------


def test_pixel_threshold_is_pixel_level_with_the_tie_convention_of_threshold_at_fpr():
    # 20 good pixels 1..20 in one image, target 0.05: k_max = 1, only the top pixel (20) may be
    # flagged, and score >= threshold is flagged.
    maps = np.arange(1.0, 21.0).reshape(1, 4, 5)
    assert pixel_threshold_at_fpr(maps, np.zeros((1, 4, 5)), 0.05) == 20.0


def test_pixel_threshold_pools_all_images():
    # Two good images of 10 pixels each (1..10 and 11..20) pool to the same 20 pixels.
    maps = np.arange(1.0, 21.0).reshape(2, 2, 5)
    assert pixel_threshold_at_fpr(maps, np.zeros((2, 2, 5)), 0.05) == 20.0


def test_pixel_threshold_rejects_a_defect_pixel():
    masks = np.zeros((1, 4, 5))
    masks[0, 0, 0] = 1
    with pytest.raises(ValueError, match="good images only"):
        pixel_threshold_at_fpr(np.ones((1, 4, 5)), masks, 0.05)


@pytest.mark.parametrize("fpr", [0.0, 1.0, -0.1, 1.5, float("nan"), True, "0.05"])
def test_pixel_threshold_rejects_fpr_outside_open_unit_interval(fpr):
    with pytest.raises(ValueError, match="fpr"):
        pixel_threshold_at_fpr(np.ones((1, 4, 5)), np.zeros((1, 4, 5)), fpr)


# --- recall by size -------------------------------------------------------------------------


def _two_region_stack():
    """Image with a 1-px region (peak 5), a 2x2 region (peak 3) and a 2x3 region (peak 1)."""
    maps = np.zeros((1, 8, 8))
    masks = np.zeros((1, 8, 8))
    masks[0, 0, 0] = 1
    maps[0, 0, 0] = 5.0
    masks[0, 3:5, 3:5] = 1
    maps[0, 3, 3] = 3.0
    masks[0, 6:8, 0:3] = 1
    maps[0, 6, 0] = 1.0
    return maps, masks


def test_groups_follow_edges_and_use_patch_area():
    # patch_size 1: sizes are 1, 4 and 6 pixels. Edges (2, 5): groups [0,2), [2,5), [5,inf).
    # Threshold 2: peaks 5 (detected), 3 (detected), 1 (missed).
    maps, masks = _two_region_stack()
    result = recall_by_size(maps, masks, 2.0, patch_size=1, bin_edges=(2, 5))
    assert isinstance(result, RecallBySize)
    assert result.groups == (
        SizeGroup(low=0.0, high=2.0, n_regions=1, n_detected=1, recall=1.0),
        SizeGroup(low=2.0, high=5.0, n_regions=1, n_detected=1, recall=1.0),
        SizeGroup(low=5.0, high=math.inf, n_regions=1, n_detected=0, recall=0.0),
    )


def test_empty_group_has_nan_recall_and_no_division_by_zero():
    maps, masks = _two_region_stack()
    result = recall_by_size(maps, masks, 2.0, patch_size=1, bin_edges=(10, 20))
    first, middle, last = result.groups
    assert (first.n_regions, first.n_detected, first.recall) == (3, 2, pytest.approx(2 / 3))
    for group in (middle, last):
        assert group.n_regions == 0
        assert group.n_detected == 0
        assert math.isnan(group.recall)


def test_masks_without_region_give_nan_everywhere():
    result = recall_by_size(np.zeros((1, 4, 4)), np.zeros((1, 4, 4)), 1.0)
    assert all(g.n_regions == 0 and math.isnan(g.recall) for g in result.groups)


def test_defaults_are_the_module_constants():
    result = recall_by_size(np.zeros((1, 4, 4)), np.zeros((1, 4, 4)), 1.0)
    assert len(result.groups) == len(SIZE_BIN_EDGES) + 1
    assert [g.low for g in result.groups] == [0.0, *SIZE_BIN_EDGES]
    assert [g.high for g in result.groups] == [*SIZE_BIN_EDGES, math.inf]
    assert PATCH_SIZE > 0


def test_lower_edge_is_inclusive_and_size_is_area_over_patch_squared():
    # Edges (1,): groups [0,1) and [1,inf). With patch_size 14 (196 px per patch):
    # 14x14 = 196 px = exactly 1 patch -> group starting at 1; 13x15 = 195 px -> below 1.
    maps = np.ones((2, 40, 40))
    masks = np.stack([_square(40, 2, 2, 14), np.zeros((40, 40), dtype=np.uint8)])
    masks[1, 0:13, 0:15] = 1
    result = recall_by_size(maps, masks, 1.0, patch_size=14, bin_edges=(1,))
    below, at_one = result.groups
    assert (below.n_regions, at_one.n_regions) == (1, 1)


def test_same_square_defect_at_two_resolutions():
    # A square of 20 px at 392 (area 400 -> 400/196 = 2.04 patches) and the same defect at 644
    # (scale 644/392 = 1.643: side 33 px, area 1089 -> 1089/196 = 5.56 patches).
    # Edges (2, 5): groups [0,2), [2,5), [5,inf): the first lands in the middle, the second last.
    small = _square(392, 100, 100, 20)[None]
    large = _square(644, 100, 100, 33)[None]
    res_small = recall_by_size(np.ones(small.shape), small, 1.0, bin_edges=(2, 5))
    res_large = recall_by_size(np.ones(large.shape), large, 1.0, bin_edges=(2, 5))
    assert [g.n_regions for g in res_small.groups] == [0, 1, 0]
    assert [g.n_regions for g in res_large.groups] == [0, 0, 1]


def test_one_hot_pixel_detects_the_region():
    maps = np.zeros((1, 6, 6))
    masks = np.zeros((1, 6, 6))
    masks[0, 1:5, 1:5] = 1  # 16-px region, only one pixel is hot
    maps[0, 2, 3] = 7.0
    result = recall_by_size(maps, masks, 7.0, patch_size=1, bin_edges=(1,))
    assert [g.n_detected for g in result.groups] == [0, 1]


def test_score_equal_to_threshold_is_detected_and_just_above_is_not():
    maps = np.zeros((1, 4, 4))
    masks = np.zeros((1, 4, 4))
    masks[0, 1, 1] = 1
    maps[0, 1, 1] = 2.5
    at = recall_by_size(maps, masks, 2.5, patch_size=1, bin_edges=(1,))
    above = recall_by_size(
        maps, masks, float(np.nextafter(2.5, np.inf)), patch_size=1, bin_edges=(1,)
    )
    assert at.groups[1].n_detected == 1
    assert above.groups[1].n_detected == 0


def test_diagonal_pixels_are_one_region():
    # (0,0) and (1,1) touch at a corner: one 8-connected region of 2 px, not two of 1 px.
    maps = np.ones((1, 4, 4))
    masks = np.zeros((1, 4, 4))
    masks[0, 0, 0] = masks[0, 1, 1] = 1
    result = recall_by_size(maps, masks, 1.0, patch_size=1, bin_edges=(2,))
    assert [g.n_regions for g in result.groups] == [0, 1]


def test_recall_by_size_ignores_image_order():
    maps_a, masks_a = _two_region_stack()
    maps_b = np.concatenate([maps_a, np.ones((1, 8, 8))])
    masks_b = np.concatenate([masks_a, np.zeros((1, 8, 8))])
    forward = recall_by_size(maps_b, masks_b, 2.0, patch_size=1, bin_edges=(2, 5))
    backward = recall_by_size(maps_b[::-1], masks_b[::-1], 2.0, patch_size=1, bin_edges=(2, 5))
    assert forward == backward


# --- recall by size at targets --------------------------------------------------------------


def _dev_stack():
    """One good image (pixels 1..20), one defect image with a 1-px region (peak 25) and a 2-px
    region (peak 15, the other pixel 3). Defect-image background is 0."""
    good = np.arange(1.0, 21.0).reshape(4, 5)
    bad = np.zeros((4, 5))
    bad_mask = np.zeros((4, 5))
    bad[0, 0] = 25.0
    bad_mask[0, 0] = 1
    bad[3, 3], bad[3, 4] = 15.0, 3.0
    bad_mask[3, 3:5] = 1
    return np.stack([good, bad]), np.stack([np.zeros((4, 5)), bad_mask])


def test_targets_hand_computed():
    # Good pixels 1..20 (the defect image is not used for the threshold).
    # Target 0.05: k_max = 1 -> threshold 20, FPR 1/20. Target 0.5: k_max = 10 -> the first pixel
    # that may not be flagged is 10, threshold 11, FPR 10/20.
    # patch_size 1, edges (2,): groups [0,2) holds the 1-px region (peak 25), [2,inf) the 2-px
    # region (peak 15): detected at threshold 11, not at 20.
    maps, masks = _dev_stack()
    first, second = recall_by_size_at_targets(
        maps, masks, [0.05, 0.5], patch_size=1, bin_edges=(2,)
    )
    assert (first.pixel_fpr_target, first.pixel_fpr, first.threshold) == (0.05, 0.05, 20.0)
    assert [g.n_detected for g in first.recall_by_size.groups] == [1, 0]
    assert (second.pixel_fpr_target, second.pixel_fpr, second.threshold) == (0.5, 0.5, 11.0)
    assert [g.n_detected for g in second.recall_by_size.groups] == [1, 1]
    assert [g.n_regions for g in second.recall_by_size.groups] == [1, 1]


def test_targets_from_config_keep_order_and_length():
    targets = load_config(CONFIG).recall_by_size.pixel_fpr_targets
    maps, masks = _dev_stack()
    results = recall_by_size_at_targets(maps, masks, targets, patch_size=1, bin_edges=(2,))
    assert all(isinstance(r, RecallAtTarget) for r in results)
    assert [r.pixel_fpr_target for r in results] == targets
    assert all(r.pixel_fpr <= r.pixel_fpr_target for r in results)


def test_targets_threshold_uses_good_images_only():
    # The threshold must not move when the defect image gets higher scores.
    maps, masks = _dev_stack()
    louder = maps.copy()
    louder[1] += 100.0
    base = recall_by_size_at_targets(maps, masks, [0.05], patch_size=1, bin_edges=(2,))[0]
    other = recall_by_size_at_targets(louder, masks, [0.05], patch_size=1, bin_edges=(2,))[0]
    assert base.threshold == other.threshold


def test_targets_without_good_image_raise():
    maps, masks = _dev_stack()
    with pytest.raises(ValueError, match="empty mask"):
        recall_by_size_at_targets(maps[1:], masks[1:], [0.05])


def test_targets_have_no_default():
    maps, masks = _dev_stack()
    with pytest.raises(TypeError):
        recall_by_size_at_targets(maps, masks)  # type: ignore[call-arg]


@pytest.mark.parametrize("targets", [[], [0.0], [0.05, 1.0], [-0.1], [float("nan")], "0.05", 0.05])
def test_targets_invalid_values_raise(targets):
    maps, masks = _dev_stack()
    with pytest.raises(ValueError, match="pixel_fpr_targets"):
        recall_by_size_at_targets(maps, masks, targets)


# --- invalid input --------------------------------------------------------------------------


def _ok():
    return np.ones((1, 4, 4)), np.zeros((1, 4, 4))


def test_shape_mismatch_raises_naming_the_arguments():
    maps, _ = _ok()
    with pytest.raises(ValueError, match="anomaly_maps and masks"):
        recall_by_size(maps, np.zeros((1, 4, 5)), 1.0)
    with pytest.raises(ValueError, match="anomaly_maps and masks"):
        p_ap(maps, np.zeros((2, 4, 4)))


def test_non_binary_mask_raises():
    maps, masks = _ok()
    masks[0, 0, 0] = 2
    with pytest.raises(ValueError, match="masks"):
        recall_by_size(maps, masks, 1.0)
    with pytest.raises(ValueError, match="masks"):
        p_ap(maps, masks)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_map_raises(bad):
    maps, masks = _ok()
    maps[0, 1, 1] = bad
    with pytest.raises(ValueError, match="anomaly_maps"):
        recall_by_size(maps, masks, 1.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, "1"])
def test_non_finite_threshold_raises(bad):
    maps, masks = _ok()
    with pytest.raises(ValueError, match="threshold"):
        recall_by_size(maps, masks, bad)


@pytest.mark.parametrize("bad", [0, -14, float("nan"), True])
def test_bad_patch_size_raises(bad):
    maps, masks = _ok()
    with pytest.raises(ValueError, match="patch_size"):
        recall_by_size(maps, masks, 1.0, patch_size=bad)


@pytest.mark.parametrize(
    "edges",
    [(), (0, 2), (-1, 2), (2, 2), (4, 2), (1, float("nan")), (1, float("inf")), ((1, 2),)],
)
def test_bad_bin_edges_raise(edges):
    maps, masks = _ok()
    with pytest.raises(ValueError, match="bin_edges"):
        recall_by_size(maps, masks, 1.0, bin_edges=edges)
