"""Tests for project1.metrics.aupro; expected values derived by hand in comments.

Tiny stacks have shape (N, 1, W) or (N, H, W) with a few pixels, so every curve below is written
out point by point. A curve point is (FPR, PRO) for one threshold t (flagged = score >= t); the
curve starts at (0, 0) for t above every score.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from project1.core.config import load_config
from project1.core.metrics.aupro import au_pro

LIMITS = (0.05, 0.30)  # the limits asked of au_pro; parameters of the function, not config values
ROUND0_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "round0.yaml"
RESOLUTIONS = load_config(ROUND0_CONFIG).resolutions  # frozen values are read, never hard-coded


def _stack(maps, masks):
    return np.asarray(maps, dtype=float), np.asarray(masks, dtype=int)


# --- hand-computed curves -------------------------------------------------------------------


@pytest.mark.parametrize("limit", LIMITS)
def test_perfect_map_is_one(limit):
    # Defect pixels 1, every other pixel 0. Points: (0,0), t=1 -> (0,1), t=0 -> (1,1).
    # PRO is 1 from FPR 0 on, so the area up to L is L and AU-PRO = L / L = 1.
    mask = np.zeros((2, 4, 5), dtype=int)
    mask[0, 1:3, 1:3] = 1
    mask[1, 0, 4] = 1
    assert au_pro(mask.astype(float), mask, limit) == pytest.approx(1.0)


@pytest.mark.parametrize("limit", LIMITS)
def test_inverted_map_is_zero(limit):
    # Defect pixels 0, every other pixel 1. Points: (0,0), t=1 -> (1,0), t=0 -> (1,1).
    # Up to any L < 1 the curve is PRO = 0 (the rise happens at FPR 1), so the area is 0.
    mask = np.zeros((2, 4, 5), dtype=int)
    mask[0, 1:3, 1:3] = 1
    mask[1, 0, 4] = 1
    assert au_pro(1.0 - mask, mask, limit) == pytest.approx(0.0)


@pytest.mark.parametrize(("limit", "expected"), [(0.05, 0.5125), (0.30, 0.575)])
def test_map_that_finds_one_of_two_regions(limit, expected):
    # One image of 1 x 10: regions A (col 0) and B (col 2) are single pixels, 8 pixels are
    # outside. A scores 1, B and every outside pixel score 0.
    # Points: (0,0); t=1 -> FPR 0, PRO (1 + 0) / 2 = 0.5; t=0 -> (1, 1).
    # Between (0, 0.5) and (1, 1): PRO(x) = 0.5 + 0.5 x. Area up to L = 0.5 L + 0.25 L^2,
    # so AU-PRO = 0.5 + 0.25 L: 0.5125 at L = 0.05 and 0.575 at L = 0.30.
    maps, masks = _stack([[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0]]], [[[1, 0, 1, 0, 0, 0, 0, 0, 0, 0]]])
    assert au_pro(maps, masks, limit) == pytest.approx(expected)


def test_good_image_adds_false_positive_pixels():
    # Image 0 (1 x 6): outside pixels 0.1 (cols 0,1,4,5), one region of 2 pixels (cols 2,3) with
    # scores 0.9 and 0.5. Image 1 (1 x 6, good): scores 0.8, 0, 0, 0, 0, 0.
    # 10 outside pixels in all. Thresholds 0.9, 0.8, 0.5, 0.1, 0:
    #   t=0.9: FPR 0,   PRO 1/2     -> (0, 0.5)
    #   t=0.8: FPR 1/10 (the 0.8 pixel), PRO 1/2 -> (0.1, 0.5)
    #   t=0.5: FPR 0.1, PRO 1       -> (0.1, 1)
    #   t=0.1: FPR 5/10, PRO 1      -> (0.5, 1)
    #   t=0:   FPR 1, PRO 1         -> (1, 1)
    # L = 0.05: PRO = 0.5 on [0, 0.05], area 0.025, AU-PRO 0.5.
    # L = 0.30: area = 0.5 * 0.1 (to FPR 0.1) + 1 * 0.2 (FPR 0.1 to 0.3) = 0.25, AU-PRO 5/6.
    maps = [[[0.1, 0.1, 0.9, 0.5, 0.1, 0.1]], [[0.8, 0, 0, 0, 0, 0]]]
    masks = [[[0, 0, 1, 1, 0, 0]], [[0, 0, 0, 0, 0, 0]]]
    maps, masks = _stack(maps, masks)
    assert au_pro(maps, masks, 0.05) == pytest.approx(0.5)
    assert au_pro(maps, masks, 0.30) == pytest.approx(5 / 6)


def test_good_image_scoring_below_the_region_costs_nothing():
    # Region pixel 1; the other pixels of its image score 0; the good image scores 0.5 everywhere.
    # 3 + 4 = 7 outside pixels. Points: (0,0); t=1 -> (0, 1); t=0.5 -> (4/7, 1); t=0 -> (1, 1).
    # PRO is 1 from FPR 0 on, so AU-PRO = 1 at both limits.
    maps, masks = _stack([[[1, 0, 0, 0]], [[0.5, 0.5, 0.5, 0.5]]], [[[1, 0, 0, 0]], [[0] * 4]])
    assert au_pro(maps, masks, 0.05) == pytest.approx(1.0)
    assert au_pro(maps, masks, 0.30) == pytest.approx(1.0)


def test_good_image_scoring_above_the_region_pushes_pro_to_higher_fpr():
    # Region pixel 0.5; every outside pixel of the defective image scores 0, the good image
    # scores 0.7 everywhere. 3 + 4 = 7 outside pixels, 4 of them at 0.7.
    # Points: (0,0); t=0.7 -> (4/7, 0); t=0.5 -> (4/7, 1); t=0 -> (1, 1).
    # Up to L = 0.30 < 4/7 the curve is PRO = 0 -> AU-PRO 0.
    maps, masks = _stack([[[0.5, 0, 0, 0]], [[0.7] * 4]], [[[1, 0, 0, 0]], [[0] * 4]])
    assert au_pro(maps, masks, 0.30) == pytest.approx(0.0)


# --- the limit convention ---------------------------------------------------------------------


@pytest.mark.parametrize("limit", [0.05, 0.30, 0.5, 1.0])
def test_constant_map_gives_half_the_limit(limit):
    # A constant map has the points (0,0) and (1,1) only. With linear interpolation at the
    # limit PRO(x) = x on [0, L], the area is L^2 / 2 and AU-PRO = L / 2: 0.025 and 0.15.
    maps = np.full((2, 4, 4), 0.3)
    masks = np.zeros((2, 4, 4), dtype=int)
    masks[0, 1:3, 1:3] = 1
    assert au_pro(maps, masks, limit) == pytest.approx(limit / 2)


def test_curve_that_hits_the_limit_exactly_needs_no_interpolation():
    # One image of 1 x 22: region = 2 adjacent pixels (scores 0.25, 0.15); 20 outside pixels
    # 0.01 ... 0.20. Points: t=0.25 -> (0, 0.5); t=0.20 -> (1/20, 0.5); ... t=0.16 -> (0.25, 0.5);
    # t=0.15 -> (0.30, 1) (the outside pixel 0.15 and the region pixel 0.15 both flip).
    # L = 0.05 hits the point (0.05, 0.5): area 0.025, AU-PRO 0.5.
    # L = 0.30 hits (0.30, 1): area = 0.5 * 0.25 + 0.5 * (0.5 + 1) * 0.05 = 0.1625,
    # AU-PRO = 0.1625 / 0.30 = 0.54166...
    outside = [round(0.01 * k, 2) for k in range(1, 21)]
    row = [0.25, 0.15, *outside]
    maps, masks = _stack([[row]], [[[1, 1] + [0] * 20]])
    assert au_pro(maps, masks, 0.05) == pytest.approx(0.5)
    assert au_pro(maps, masks, 0.30) == pytest.approx(0.1625 / 0.3)


def test_limit_one_integrates_the_whole_curve():
    # Same data as the one-of-two-regions test: PRO(x) = 0.5 + 0.5 x, area on [0, 1] = 0.75.
    maps, masks = _stack([[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0]]], [[[1, 0, 1, 0, 0, 0, 0, 0, 0, 0]]])
    assert au_pro(maps, masks, 1.0) == pytest.approx(0.75)


# --- regions --------------------------------------------------------------------------------


def test_diagonal_pixels_are_one_region():
    # 3 x 4 image, region pixels (0,0), (1,1) touching diagonally, and (1,3) alone; 9 outside
    # pixels, all scoring 0.1. Scores: (0,0) 0.9, (1,1) 0.05, (1,3) 0.9.
    # 8-connectivity: 2 regions, PRO at t=0.9 is (1/2 + 1) / 2 = 0.75. Curve: (0,0), (0,0.75),
    # t=0.1 -> (1, 0.75), t=0.05 -> (1, 1). Area up to L is 0.75 L, AU-PRO 0.75.
    # (With 4-connectivity it would be 3 regions and (1 + 0 + 1) / 3 = 0.667.)
    maps = np.full((1, 3, 4), 0.1)
    masks = np.zeros((1, 3, 4), dtype=int)
    masks[0, 0, 0] = masks[0, 1, 1] = masks[0, 1, 3] = 1
    maps[0, 0, 0], maps[0, 1, 1], maps[0, 1, 3] = 0.9, 0.05, 0.9
    for limit in LIMITS:
        assert au_pro(maps, masks, limit) == pytest.approx(0.75)


def test_regions_weigh_the_same_whatever_their_size():
    # Region 1: 1 pixel scoring 1. Region 2: 4 pixels scoring 0. Outside pixels 0.5 (11 of them
    # in a 1 x 16 row). Points: t=1 -> (0, 1/2); t=0.5 -> (1, 1/2); t=0 -> (1, 1).
    # PRO = (1 + 0) / 2 = 0.5 flat up to FPR 1, AU-PRO 0.5 (a pixel-weighted mean would be 0.2).
    row = [1.0, *([0.5] * 5), *([0.0] * 4), *([0.5] * 6)]
    mask = [1, *([0] * 5), *([1] * 4), *([0] * 6)]
    maps, masks = _stack([[row]], [[mask]])
    assert au_pro(maps, masks, 0.3) == pytest.approx(0.5)


# --- invariances ----------------------------------------------------------------------------


def _random_stack(seed=0, shape=(5, 20, 30)):
    rng = np.random.default_rng(seed)
    maps = rng.normal(size=shape)
    masks = np.zeros(shape, dtype=bool)
    masks[0, 3:6, 4:9] = True
    masks[1, 8:10, 10:12] = True
    masks[1, 11, 15] = True  # a second region in image 1
    masks[2, 0:4, 0:4] = True  # images 3 and 4 are good
    maps[masks] += 1.5
    return maps, masks


def test_order_of_images_does_not_matter():
    maps, masks = _random_stack()
    order = [3, 0, 4, 2, 1]
    for limit in LIMITS:
        assert au_pro(maps[order], masks[order], limit) == pytest.approx(
            au_pro(maps, masks, limit), abs=1e-12
        )


def test_only_the_order_of_scores_matters():
    maps, masks = _random_stack()
    for limit in LIMITS:
        assert au_pro(np.exp(maps), masks, limit) == pytest.approx(
            au_pro(maps, masks, limit), abs=1e-12
        )


def test_masks_may_be_bool_int_or_float():
    maps, masks = _random_stack()
    expected = au_pro(maps, masks, 0.3)
    assert au_pro(maps, masks.astype(np.uint8), 0.3) == expected
    assert au_pro(maps, masks.astype(float), 0.3) == expected


def test_float32_and_float64_maps_agree():
    maps, masks = _random_stack()
    assert au_pro(maps.astype(np.float32), masks, 0.3) == pytest.approx(
        au_pro(maps.astype(np.float32).astype(np.float64), masks, 0.3), abs=1e-12
    )


def test_inputs_are_not_modified():
    maps, masks = _random_stack()
    maps_copy, masks_copy = maps.copy(), masks.copy()
    au_pro(maps, masks, 0.3)
    assert np.array_equal(maps, maps_copy)
    assert np.array_equal(masks, masks_copy)


@pytest.mark.parametrize("size", RESOLUTIONS)
def test_works_at_every_resolution(size):
    # Square sizes of the three resolutions and a non-square shape: nothing assumes a size.
    mask = np.zeros((2, size, size), dtype=np.uint8)
    mask[0, size // 2 : size // 2 + 14, size // 3 : size // 3 + 14] = 1
    maps = mask.astype(np.float32)
    for limit in LIMITS:
        assert au_pro(maps, mask, limit) == pytest.approx(1.0)


def test_works_for_a_non_square_image():
    maps, masks = _random_stack(shape=(3, 17, 41))
    assert 0.0 <= au_pro(maps, masks, 0.3) <= 1.0


# --- exact against a naive implementation ----------------------------------------------------


def _naive_au_pro(maps, masks, limit):
    """Slow, independent AU-PRO: a loop over every distinct score, then a segment-wise area."""
    structure = np.ones((3, 3), dtype=int)
    outside = masks == 0
    points = [(0.0, 0.0)]
    for t in sorted(np.unique(maps), reverse=True):
        flagged = maps >= t
        fpr = np.count_nonzero(flagged & outside) / np.count_nonzero(outside)
        pro = 0.0
        n_regions = 0
        for i, mask in enumerate(masks):
            labels, count = ndimage.label(mask, structure)
            for k in range(1, count + 1):
                region = labels == k
                pro += np.count_nonzero(flagged[i] & region) / np.count_nonzero(region)
                n_regions += 1
        points.append((fpr, pro / n_regions))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:], strict=True):
        if x1 <= x0 or x0 >= limit:
            continue
        if x1 <= limit:
            area += 0.5 * (y0 + y1) * (x1 - x0)
        else:
            y_at = y0 + (y1 - y0) * (limit - x0) / (x1 - x0)
            area += 0.5 * (y0 + y_at) * (limit - x0)
    return area / limit


@pytest.mark.parametrize("limit", [0.05, 0.1, 0.3, 1.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_a_naive_implementation_on_random_stacks(seed, limit):
    maps, masks = _random_stack(seed=seed, shape=(5, 12, 16))
    assert au_pro(maps, masks, limit) == pytest.approx(
        _naive_au_pro(maps, masks.astype(int), limit), abs=1e-12
    )


@pytest.mark.parametrize("limit", [0.05, 0.3, 0.7])
def test_matches_a_naive_implementation_with_many_tied_scores(limit):
    # Scores rounded to one decimal: heavy ties, which must flip together on both sides.
    maps, masks = _random_stack(seed=7, shape=(5, 12, 16))
    maps = np.round(maps, 1)
    assert au_pro(maps, masks, limit) == pytest.approx(
        _naive_au_pro(maps, masks.astype(int), limit), abs=1e-12
    )


# --- cross-check against the public reference code ------------------------------------------
#
# Reference: ``adeval/au_pro.py`` of https://github.com/guojiajeremy/Dinomaly2 at commit
# d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17 (blob 0b2c1de0c2a20ce1b418977f48a690114f1e75c9),
# function ``calculate_au_pro`` (the MVTec AD evaluation method: per-region overlap against pixel
# FPR, 8-connected regions, thresholds at equidistant ranks of the outside-mask scores).
# The repository has no LICENSE file, so the code is NOT vendored: it was run once on the
# stack below and its outputs are pinned here. To redo: save that file, call
# ``calculate_au_pro(list(masks.astype(np.uint8)), list(maps), integration_limit=L,
# num_thresholds=N)[0]``. The data are built with plain arithmetic (no random generator), so
# they are the same on every numpy version.

# Reference outputs on `_reference_stack()`; 4559 outside pixels.
_REF_100_THRESHOLDS = {0.05: 0.05383432996181043, 0.30: 0.27478004435670594}
_REF_ALL_THRESHOLDS = {0.05: 0.0570148180643903, 0.30: 0.2740184250932221}  # num_thresholds=4559


def _reference_stack():
    n, h, w = 6, 24, 32
    base = (np.arange(n * h * w, dtype=np.float64) * 0.6180339887498949 % 1.0).reshape(n, h, w)
    masks = np.zeros((n, h, w), dtype=bool)
    masks[0, 4:7, 5:9] = True  # 12 pixels
    masks[0, 15:17, 20:22] = True  # 4 pixels, second region of the same image
    masks[1, 10:13, 10:12] = True  # 6 pixels
    masks[2, 2, 3] = True  # 1 pixel
    masks[2, 20:22, 25] = True  # 2 pixels
    masks[3, 8:12, 14:20] = True  # 24 pixels; images 4 and 5 are good
    maps = np.where(masks, np.sqrt(base), base)  # defects score higher, but overlap the rest
    return maps, masks


@pytest.mark.parametrize("limit", LIMITS)
def test_agrees_with_the_reference_code_at_every_threshold(limit):
    # Difference (ours - reference with a threshold at every outside pixel): at 0.05
    # 0.056862 - 0.057015 = -1.5e-4; at 0.30 0.273833 - 0.274018 = -1.9e-4. Cause: the reference
    # flags with `score > t` at the outside-pixel scores only (each point is one outside pixel,
    # 1 / 4559 = 2.2e-4 of FPR, away from ours) and has no point where a defect score falls
    # between two outside scores, so it joins the two neighbours with a chord instead of our
    # vertical step. Both shrink as 1 / (outside pixels), hence the 5e-4 tolerance.
    maps, masks = _reference_stack()
    assert au_pro(maps, masks, limit) == pytest.approx(_REF_ALL_THRESHOLDS[limit], abs=5e-4)


@pytest.mark.parametrize("limit", LIMITS)
def test_reference_with_its_default_100_thresholds_is_coarser(limit):
    # With the reference default of 100 thresholds the gap is larger (0.05: 3.0e-3, 0.30: 6e-4);
    # that is its sampling error, not ours: ours is the exact curve. Tolerance 5e-3.
    maps, masks = _reference_stack()
    assert au_pro(maps, masks, limit) == pytest.approx(_REF_100_THRESHOLDS[limit], abs=5e-3)


# --- bad input ------------------------------------------------------------------------------


def _ok_pair():
    maps = np.zeros((2, 4, 4))
    masks = np.zeros((2, 4, 4), dtype=int)
    masks[0, 1, 1] = 1
    return maps, masks


def test_masks_without_a_defect_pixel_raise():
    maps, masks = _ok_pair()
    with pytest.raises(ValueError, match="no defect pixel"):
        au_pro(maps, np.zeros_like(masks), 0.05)


def test_masks_covering_every_pixel_raise():
    maps, _ = _ok_pair()
    with pytest.raises(ValueError, match="every pixel"):
        au_pro(maps, np.ones((2, 4, 4), dtype=int), 0.05)


def test_shape_mismatch_raises():
    maps, masks = _ok_pair()
    with pytest.raises(ValueError, match="same shape"):
        au_pro(maps, masks[:, :3], 0.05)
    with pytest.raises(ValueError, match="same shape"):
        au_pro(maps[:1], masks, 0.05)


@pytest.mark.parametrize("shape", [(4, 4), (1, 2, 4, 4), (0, 4, 4), (2, 0, 4)])
def test_wrong_dimensions_or_empty_raise(shape):
    _, masks = _ok_pair()
    with pytest.raises(ValueError, match="anomaly_maps"):
        au_pro(np.zeros(shape), masks, 0.05)


def test_non_binary_mask_raises():
    maps, masks = _ok_pair()
    masks[1, 0, 0] = 2
    with pytest.raises(ValueError, match="only 0"):
        au_pro(maps, masks, 0.05)
    masks[1, 0, 0] = -1
    with pytest.raises(ValueError, match="only 0"):
        au_pro(maps, masks, 0.05)
    masks = masks.astype(float)
    masks[1, 0, 0] = 0.5
    with pytest.raises(ValueError, match="only 0"):
        au_pro(maps, masks, 0.05)
    masks[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="only 0"):
        au_pro(maps, masks, 0.05)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_map_raises(bad):
    maps, masks = _ok_pair()
    maps[1, 2, 2] = bad
    with pytest.raises(ValueError, match="finite"):
        au_pro(maps, masks, 0.05)


@pytest.mark.parametrize("limit", [0, 0.0, -0.1, 1.0001, 2, np.nan, np.inf, True, None, "0.05"])
def test_limit_outside_zero_one_raises(limit):
    maps, masks = _ok_pair()
    with pytest.raises(ValueError, match="fpr_limit"):
        au_pro(maps, masks, limit)


def test_non_numeric_input_raises():
    _, masks = _ok_pair()
    with pytest.raises(ValueError, match="anomaly_maps"):
        au_pro(np.full((2, 4, 4), "a"), masks, 0.05)
    with pytest.raises(ValueError, match="anomaly_maps"):
        au_pro([[1, 2], [3]], masks, 0.05)
