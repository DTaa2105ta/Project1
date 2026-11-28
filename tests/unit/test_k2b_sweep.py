"""Unit tests of ``project1.analysis.k2b_sweep`` (k2b phase B), hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from project1.analysis.k2b_sweep import (
    TYPE_DISC,
    TYPE_OTHER,
    TYPE_SCRATCH,
    GridRegion,
    bilinear_matrix,
    blur_sweep,
    blur_upstream,
    choose,
    dof,
    fused_grid_maps,
    grid_regions_for_image,
    native_type,
    recall_groups,
    region_peaks,
    sigma_grid,
    upstream_kernel,
)


def test_bilinear_align_corners_true_upsample():
    np.testing.assert_allclose(
        bilinear_matrix(2, 3, True), [[1, 0], [0.5, 0.5], [0, 1]], atol=1e-12
    )


def test_bilinear_align_corners_false_upsample_clamps_both_ends():
    # src = (d + 0.5) * 0.5 - 0.5 = -0.25 (clamped to 0), 0.25, 0.75, 1.25 (i1 clamped to 1)
    np.testing.assert_allclose(
        bilinear_matrix(2, 4, False),
        [[1, 0], [0.75, 0.25], [0.25, 0.75], [0, 1]],
        atol=1e-12,
    )


def test_bilinear_align_corners_false_downsample():
    # src = (d + 0.5) * 2 - 0.5 = 0.5, 2.5: plain average of pixel pairs
    np.testing.assert_allclose(
        bilinear_matrix(4, 2, False), [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]], atol=1e-12
    )


def test_bilinear_same_size_is_identity():
    np.testing.assert_allclose(bilinear_matrix(46, 46, True), np.eye(46), atol=1e-12)


def test_upstream_kernel_values():
    k = upstream_kernel()
    assert k.shape == (5, 5)
    assert k.sum() == pytest.approx(1.0)
    assert k[2, 2] / k[0, 0] == pytest.approx(math.exp(8 / 32))  # corner distance^2 = 8, sigma 4


def test_upstream_blur_zero_padding_darkens_corners_sweep_blur_does_not():
    ones = np.ones((16, 16))
    k = upstream_kernel()
    assert blur_upstream(ones)[0, 0] == pytest.approx(k[2:, 2:].sum())  # 3 x 3 of 5 x 5 inside
    assert blur_upstream(ones)[8, 8] == pytest.approx(1.0)
    np.testing.assert_allclose(blur_sweep(ones, 2.0), ones, atol=1e-12)  # reflect keeps 1
    x = np.random.default_rng(0).random((16, 16))
    np.testing.assert_array_equal(blur_sweep(x, 0.0), x)


def test_sigma_grid_in_patch_units():
    assert sigma_grid(1.0, 644) == pytest.approx(14 * 256 / 644)  # 5.565 grid px
    assert sigma_grid(0.5, 1024) == pytest.approx(1.75)


def test_fusions():
    rng = np.random.default_rng(1)
    g = rng.random((2, 3, 4, 4)).astype(np.float32)
    s1 = fused_grid_maps(g, 8, "S1")
    s2 = fused_grid_maps(g, 8, "S2")
    np.testing.assert_allclose(fused_grid_maps(g, 8, "mean"), (s1 + s2) / 2, atol=1e-12)
    mx = fused_grid_maps(g, 8, "max")
    assert (mx >= np.maximum(s1, s2) - 1e-12).all() or (mx >= (s1 + s2) / 2 - 1e-12).all()
    with pytest.raises(ValueError):
        fused_grid_maps(g, 8, "min")


def test_freeze_rule_ties():
    cells = [
        {"fusion": "S1", "sigma": 0.0, "aupro_005": 0.30001},
        {"fusion": "mean", "sigma": 0.5, "aupro_005": 0.29999},  # equal at 4 decimals
        {"fusion": "max", "sigma": 0.25, "aupro_005": 0.2},
    ]
    # tie at 0.3000: dof(S1, 0) = 1 and dof(mean, 0.5) = 1 -> smaller sigma wins -> S1
    assert choose(cells)["fusion"] == "S1"
    cells.append({"fusion": "mean", "sigma": 0.0, "aupro_005": 0.30004})  # dof 0
    assert choose(cells) == cells[-1]
    assert dof("mean", 0.0) == 0 and dof("max", 1.0) == 2


def test_native_type():
    assert native_type({"area": 97, "bbox_hw": [11, 11], "elongation": 0.09, "width": 11.3}) == (
        TYPE_DISC
    )
    assert native_type({"area": 40, "bbox_hw": [3, 20], "elongation": 5.0, "width": 4}) == (
        TYPE_SCRATCH
    )
    assert native_type({"area": 400, "bbox_hw": [20, 20], "elongation": 5, "width": 20}) == (
        TYPE_OTHER
    )


def test_grid_regions_mapping_and_mixed_type():
    native = np.zeros((16, 16), int)
    native[0:4, 0:4] = 1  # under grid pixel (0, 0)
    native[0:4, 4:6] = 2  # under grid pixel (0, 1)
    native[12:16, 12:16] = 3
    rows = [
        {"area": 97, "bbox_hw": [11, 11], "elongation": 0.1, "width": 11.3},
        {"area": 40, "bbox_hw": [3, 20], "elongation": 6, "width": 3},
        {"area": 16, "bbox_hw": [4, 4], "elongation": 0.3, "width": 4},
    ]
    grid = np.zeros((4, 4), np.uint8)
    grid[0, 0] = grid[0, 1] = 1  # one grid region spanning natives 1 and 2 -> mixed -> other
    grid[3, 3] = 1
    regs = grid_regions_for_image(7, grid, native, rows)
    assert [(r.image, r.label, r.region_type, r.n_native) for r in regs] == [
        (7, 1, TYPE_OTHER, 2),
        (7, 2, TYPE_OTHER, 1),
    ]
    assert regs[0].width == 11.3  # native 1 overlaps 16 pixels, native 2 only 8


def test_recall_denominator_never_shrinks():
    """A region with zero score is a miss; every region of every (resampled) image counts."""
    masks = np.zeros((3, 8, 8), np.uint8)
    masks[0, 1:3, 1:3] = 1
    masks[0, 5:7, 5:7] = 1
    masks[1, 0, 0] = 1
    maps = np.zeros((3, 8, 8))
    maps[0, 1, 1] = 0.9  # only the first region is hot
    peaks = region_peaks(maps, masks)
    regions = [
        GridRegion(0, 1, TYPE_SCRATCH, 3.0, 1),
        GridRegion(0, 2, TYPE_DISC, 11.3, 1),
        GridRegion(1, 1, TYPE_OTHER, 20.0, 1),
    ]
    out = recall_groups(peaks, regions, threshold=0.5)
    assert out["all"] == (1, 3)
    assert out["type:scratch-like"] == (1, 1)
    assert out["type:stamped disc"] == (0, 1)
    assert out["half_patch_644:under"] == (1, 1)  # 11.3 px is above 11.13
    assert out["half_patch_644:over"] == (0, 2)
    assert out["width:[0,4)"] == (1, 1)
    # a resample that repeats image 0 counts its regions twice; image 2 (good) adds none
    assert recall_groups(peaks, regions, 0.5, np.array([0, 0, 2]))["all"] == (2, 4)
    with pytest.raises(AssertionError):
        recall_groups(peaks, regions[:2], 0.5)  # an image whose regions are not all listed


# ---- phase C: tiled arms -------------------------------------------------------------------------


def test_stitch_mean_over_covering_tiles():
    """Two 4-px tiles on a 6-px frame overlapping in columns 2-3: the overlap is their mean."""
    from project1.analysis.k2b_sweep import stitch_mean

    tiles = np.stack([np.full((4, 4), 1.0), np.full((4, 4), 3.0)])
    out = stitch_mean(tiles, [(0, 0), (0, 2)], crop=4, native=6)
    assert out[0, 0] == 1.0 and out[0, 2] == 2.0 and out[0, 3] == 2.0 and out[0, 5] == 3.0
    assert np.all(out[4:] == 0.0)  # rows 4-5: no tile covers them


def test_region_outside_every_tile_is_a_miss_and_stays_counted():
    """A GT region in pixels covered by no tile keeps score 0: a miss, still in the denominator."""
    from project1.analysis.k2b_sweep import UNCOVERED_SCORE, stitch_mean

    tiles = np.stack([np.full((4, 4), 0.9)])
    m = stitch_mean(tiles, [(0, 0)], crop=4, native=8)
    assert m[6, 6] == UNCOVERED_SCORE == 0.0
    masks = np.zeros((1, 8, 8), np.uint8)
    masks[0, 1:3, 1:3] = 1  # inside the tile
    masks[0, 6:8, 6:8] = 1  # outside every tile
    peaks = region_peaks(m[None], masks)
    regions = [GridRegion(0, 1, TYPE_OTHER, 20.0, 1), GridRegion(0, 2, TYPE_DISC, 11.3, 1)]
    out = recall_groups(peaks, regions, threshold=0.5)
    assert out["all"] == (1, 2)
    assert out["type:stamped disc"] == (0, 1)


def test_tiled_grid_maps_constant_and_full_cover():
    """Constant per-tile S1 maps stitch to the same constant on the 256 grid (mean of equals)."""
    from project1.analysis.k2b_sweep import tiled_grid_maps
    from project1.core.data import tile_origins

    origins = tile_origins(1024, 518, 259)
    tiles = [(y, x) for y in origins for x in origins]
    g = np.zeros((1, len(tiles), 3, 37, 37), np.float32)
    g[:, :, 0] = 0.25
    out = tiled_grid_maps(g, tiles, 518, 1024, "S1")
    assert out.shape == (1, 256, 256)
    assert np.allclose(out, 0.25)


def test_size_bin_label_and_size_groups():
    from project1.analysis.k2b_sweep import size_bin_label

    assert size_bin_label(3.0, 2.0, (1, 2, 4)) == "<1"  # 0.75 patch
    assert size_bin_label(4.0, 2.0, (1, 2, 4)) == "1-2"  # exactly 1: lower edge inclusive
    assert size_bin_label(12.0, 2.0, (1, 2, 4)) == "2-4"
    assert size_bin_label(16.0, 2.0, (1, 2, 4)) == ">=4"
    peaks = [np.array([0.9, 0.1])]
    regions = [
        GridRegion(0, 1, TYPE_OTHER, 20.0, 1, "<1"),
        GridRegion(0, 2, TYPE_OTHER, 20.0, 1, "<1"),
    ]
    assert recall_groups(peaks, regions, 0.5)["size:<1"] == (1, 2)
