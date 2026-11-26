"""Tests for project1.casting_stats on a tiny synthetic dataset (hand-computed values)."""

import json

import numpy as np
from PIL import Image

from project1.analysis import casting_stats as cs


def _save(path, arr, mode="L"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode=mode).save(path)


def _mask(blocks):
    m = np.zeros((1024, 1024), np.uint8)
    for y, x, h, w in blocks:
        m[y : y + h, x : x + w] = 255
    return m


def test_connectivity_is_eight():
    m = np.zeros((10, 10), bool)
    m[0, 0] = m[1, 1] = True  # diagonal neighbours: one region under 8-connectivity
    assert cs._label_count_and_largest(m) == (1, 2)


def test_mask_stats_hand_computed():
    # 14x14 block = exactly 1 patch at native; 2 separate regions.
    m = _mask([(100, 100, 14, 14), (500, 500, 7, 7)]) > 0
    s = cs.mask_stats(m)
    assert s["regions"] == 2
    assert np.isclose(s["area_pct"], 100 * (196 + 49) / 1024**2)
    # at 392px the scale is 0.3828: area shrinks by ~0.1466 -> ~0.15 patch for the big block
    assert 0.1 < s["largest"][392] < 0.2
    assert 0.9 < s["largest"][1022] < 1.0 or np.isclose(s["largest"][1022], 1.0, atol=0.1)


def test_analyze_end_to_end_and_issues(tmp_path):
    for c in cs.CLASSES:
        root = tmp_path / f"Casting_{c}"
        _save(root / "train" / "good" / "a.jpg", np.full((1024, 1024), 40))
        _save(root / "test" / "good" / "b.jpg", np.full((1024, 1024), 60))
        _save(root / "test" / "defective" / "d1.jpg", np.full((1024, 1024), 50))
        _save(root / "ground_truth" / "defective" / "d1_mask.png", _mask([(10, 10, 28, 28)]))
    # class1: extra defective image without mask, orphan mask, wrong-size image
    r1 = tmp_path / "Casting_class1"
    _save(r1 / "test" / "defective" / "d2.jpg", np.full((1024, 1024), 50))
    _save(r1 / "ground_truth" / "defective" / "orphan_mask.png", _mask([(0, 0, 3, 3)]))
    _save(r1 / "train" / "good" / "small.jpg", np.full((64, 64), 10))

    result, issues = cs.analyze(tmp_path)
    c1 = result["classes"]["class1"]
    assert (c1["train_good"], c1["test_good"], c1["test_defective"]) == (2, 1, 2)
    assert c1["masks_paired"] == 1 and c1["masks_unpaired"] == 1
    kinds = {i["kind"] for i in issues}
    assert kinds == {
        "defective_image_without_mask",
        "mask_without_defective_image",
        "not_1024x1024",
    }
    p = result["classes"]["pooled"]
    assert p["train_good"] == 4 and p["masks_paired"] == 3
    assert np.isclose(c1["brightness_test_good"], 60.0)
    assert np.isclose(p["median_area_pct"], 100 * 784 / 1024**2, atol=1e-3)
    # no per-image data and nothing split-like in the output
    dumped = json.dumps(result)
    assert "d1" not in dumped and "split" not in dumped.lower()


def test_main_is_byte_identical(tmp_path):
    data = tmp_path / "data"
    for c in cs.CLASSES:
        root = data / f"Casting_{c}"
        _save(root / "train" / "good" / "a.jpg", np.full((1024, 1024), 40))
        _save(root / "test" / "good" / "b.jpg", np.full((1024, 1024), 60))
        _save(root / "test" / "defective" / "d.jpg", np.full((1024, 1024), 50))
        _save(root / "ground_truth" / "defective" / "d_mask.png", _mask([(10, 10, 28, 28)]))
    outs = []
    for name in ("o1", "o2"):
        cs.main(["--data", str(data), "--out", str(tmp_path / name)])
        outs.append((tmp_path / name / "summary.json").read_bytes())
    assert outs[0] == outs[1]
    assert (tmp_path / "o1" / "report.md").exists()
