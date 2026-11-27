"""Unit tests of ``project1.analysis.defect_geometry`` (k2b phase A), hand-computed values."""

from __future__ import annotations

import numpy as np
import pytest

from project1.analysis.defect_geometry import (
    bucket_label,
    patch_native_px,
    region_geometry,
    zhang_suen,
)
from project1.core.metrics.regions import label_regions


def test_single_pixel_is_its_own_skeleton():
    m = np.zeros((5, 5), np.uint8)
    m[2, 2] = 1
    (g,) = region_geometry(m)
    # EDT of an isolated pixel is 1 -> width 2*1 = 2 (documented +1 bias); length 1; area 1.
    assert g == {"area": 1, "length": 1, "width": 2.0, "elongation": 0.5, "bbox_hw": [1, 1]}


def test_one_pixel_line_keeps_its_endpoints():
    m = np.zeros((5, 14), np.uint8)
    m[2, 2:12] = 1  # 10 pixels
    assert zhang_suen(m).sum() == 10
    (g,) = region_geometry(m)
    assert (g["area"], g["length"], g["width"], g["elongation"]) == (10, 10, 2.0, 5.0)


def test_three_pixel_bar_width():
    m = np.zeros((7, 30), np.uint8)
    m[2:5, 3:27] = 1  # 3 x 24 bar: the middle row has EDT 2 -> width 4
    (g,) = region_geometry(m)
    assert g["area"] == 72
    assert g["width"] == 4.0
    assert 18 <= g["length"] <= 24  # thinning shortens the ends by at most one pixel each side


def test_denominator_one_row_per_region_none_dropped():
    """Every 8-connected region gets a row, including single pixels and diagonal pairs."""
    rng = np.random.default_rng(0)
    m = (rng.random((64, 64)) > 0.93).astype(np.uint8)
    m[10:20, 10:40] = 1
    _, count = label_regions(m)
    rows = region_geometry(m)
    assert count > 20
    assert len(rows) == count
    assert sum(r["area"] for r in rows) == int(m.sum())


def test_block_that_thins_away_uses_medial_centre():
    m = np.zeros((6, 6), np.uint8)
    m[2:4, 2:4] = 1  # 2 x 2 block: Zhang-Suen erases it entirely
    assert zhang_suen(m).sum() == 0
    (g,) = region_geometry(m)
    # every pixel has EDT 1 (the maximum) -> skeleton = the 4 pixels, width 2.
    assert (g["length"], g["width"], g["area"]) == (4, 2.0, 4)


def test_even_disc_is_not_lost():
    yy, xx = np.mgrid[:30, :30]
    m = ((yy - 14.5) ** 2 + (xx - 14.5) ** 2 <= 13**2).astype(np.uint8)  # 26-px disc
    (g,) = region_geometry(m)
    assert g["length"] < 10  # medial centre, not the whole region
    assert g["width"] > 20


def test_diagonal_pixels_are_one_region():
    m = np.zeros((4, 4), np.uint8)
    m[0, 0] = m[1, 1] = 1
    assert len(region_geometry(m)) == 1


def test_patch_native_px_and_buckets():
    assert patch_native_px(1024, 1024) == 14.0
    assert patch_native_px(392, 1024) == pytest.approx(36.5714, abs=1e-4)
    assert patch_native_px(644, 1024) == pytest.approx(22.2609, abs=1e-4)
    assert bucket_label(3.99) == "[0,4)"
    assert bucket_label(4.0) == "[4,8)"
    assert bucket_label(64.0) == "[64,inf)"
