"""Tests for project1.mask_loss; every expected value is derived by hand (see comments)."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import project1.analysis.mask_loss as ml
from project1.analysis.mask_loss import (
    DECISIVE_GRID,
    NATIVE_GRID,
    ImageLoss,
    decide,
    image_loss,
    load_dev_defective,
    render_report,
    summarize,
)
from project1.core.split import CLASSES, document_hash

NATIVE = 56  # synthetic masks: 56 -> 14 is a factor 4, 56 -> 28 a factor 2


def _mask_with(boxes):
    m = np.zeros((NATIVE, NATIVE), dtype=bool)
    for r0, r1, c0, c1 in boxes:
        m[r0:r1, c0:c1] = True
    return m


# --- the grid test on one image -------------------------------------------------------------


def test_image_loss_hand_computed_regions():
    # Three far-apart regions, labelled in row-major order: A (4x4 at 8..12), B (one pixel),
    # C (2x2 at 40..42). Bilinear resize with a triangle kernel of support = the scale factor:
    #  - at 14 (factor 4) the aligned 4x4 block keeps 0.75 * 0.75 = 0.5625 >= 0.5 -> kept;
    #    the single pixel and the 2x2 block stay below 0.5 -> lost;
    #  - at 28 (factor 2) the aligned 2x2 block keeps 0.75 * 0.75 = 0.5625 -> kept; the pixel is
    #    lost.
    mask = _mask_with([(8, 12, 8, 12), (30, 31, 30, 31), (40, 42, 40, 42)])
    res = image_loss("Casting_class1/test/defective/x.jpg", "Casting_class1", mask, (14, 28))
    assert res.areas == (16, 1, 4)
    assert res.lost[14] == (False, True, True)
    assert res.lost[28] == (False, True, False)
    assert res.n_regions == 3
    assert res.n_lost(14) == 2
    assert not res.loses_all(14)


def test_region_is_tested_alone_not_with_its_neighbours():
    # Two 2x2 blocks 1 pixel apart (rows 8..10 and 11..13, same columns) are separate regions
    # (the gap row is background), each tested on its own: at 14 both vanish even though together
    # they would fill a 4-row band.
    mask = _mask_with([(8, 10, 8, 10), (11, 13, 8, 10)])
    res = image_loss("i", "c", mask, (14,))
    assert res.areas == (4, 4)
    assert res.lost[14] == (True, True)
    assert res.loses_all(14)


def test_diagonal_pixels_are_one_region():
    mask = np.zeros((NATIVE, NATIVE), dtype=bool)
    mask[10, 10] = mask[11, 11] = True
    res = image_loss("i", "c", mask, (14,))
    assert res.areas == (2,)
    assert res.lost[14] == (True,)


def test_empty_mask_has_no_region_and_cannot_lose_all():
    res = image_loss("i", "c", np.zeros((NATIVE, NATIVE), dtype=bool), (14, 28))
    assert res.n_regions == 0
    assert res.lost == {14: (), 28: ()}
    assert not res.loses_all(14)


# --- counts ---------------------------------------------------------------------------------


def _img(name, cls, areas, lost256, lost392=None):
    lost392 = lost256 if lost392 is None else lost392
    return ImageLoss(name, cls, tuple(areas), {256: tuple(lost256), 392: tuple(lost392)})


def test_summarize_counts_and_areas():
    a = _img("a", "c1", [5, 9], [True, False], [True, True])
    b = _img("b", "c1", [3], [True])
    c = _img("c", "c2", [], [])
    s = summarize([a, b, c])
    assert s.n_images == 3
    assert s.n_images_without_region == 1
    assert s.n_regions == 3
    assert s.n_lost == {256: 2, 392: 3}
    # b loses all at both grids; a loses all only at 392
    assert s.n_images_losing_all == {256: 1, 392: 2}
    assert s.lost_areas == {256: (3, 5), 392: (3, 5, 9)}


# --- the verdict, including the 1% boundary -------------------------------------------------


def _many(n_regions, n_lost, per_image=10):
    """Images with ``per_image`` regions each (so none loses all); ``n_lost`` lost at 256."""
    imgs, left, k = [], n_lost, 0
    while n_regions - sum(i.n_regions for i in imgs) > 0:
        n = min(per_image, n_regions - sum(i.n_regions for i in imgs))
        lost = [left > j for j in range(n)]
        left -= sum(lost)
        imgs.append(_img(f"i{k}", "c1", [100] * n, lost))
        k += 1
    return imgs


def test_verdict_exactly_one_percent_passes():
    # 1 lost of 100 regions = exactly 1%: the boundary passes.
    v = decide(_many(100, 1))
    assert v.grid == DECISIVE_GRID
    assert v.lost_within_limit
    assert (v.n_lost, v.n_regions) == (1, 100)


def test_verdict_just_over_one_percent_fails():
    # 2 of 100 = 2% > 1%
    v = decide(_many(100, 2))
    assert v.grid == NATIVE_GRID
    assert not v.lost_within_limit
    assert "2 of 100" in v.reason


def test_verdict_101_regions_with_one_lost_passes():
    # 1 of 101 < 1%; 2 of 101 > 1% (2 * 100 = 200 > 101)
    assert decide(_many(101, 1)).grid == DECISIVE_GRID
    assert decide(_many(101, 2)).grid == NATIVE_GRID


def test_image_losing_all_regions_forces_native_even_under_one_percent():
    # 1 lost of 200 = 0.5%, but it is the only region of its image.
    imgs = _many(199, 0) + [_img("only", "c1", [4], [True])]
    v = decide(imgs)
    assert v.n_lost == 1 and v.n_regions == 200
    assert v.lost_within_limit
    assert v.n_images_losing_all == 1
    assert v.grid == NATIVE_GRID


def test_zero_lost_regions_gives_the_256_grid():
    assert decide(_many(30, 0)).grid == DECISIVE_GRID


def test_392_never_enters_the_verdict():
    imgs = [_img(f"i{k}", "c1", [100] * 10, [False] * 10, [True] * 10) for k in range(10)]
    assert decide(imgs).grid == DECISIVE_GRID  # everything is lost at 392, nothing at 256


def test_verdict_without_any_region_raises():
    with pytest.raises(ValueError, match="no region"):
        decide([_img("e", "c1", [], [])])


# --- reading the dev masks only -------------------------------------------------------------


def _save_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((NATIVE, NATIVE, 3), dtype=np.uint8)).save(path)


def _save_mask(path: Path, boxes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_mask_with(boxes).astype(np.uint8) * 255).save(path)


@pytest.fixture
def world(tmp_path):
    """Per class: dev good g1, dev defective d1 (two regions), holdout defective h1 whose image and
    mask files do NOT exist (a read of them would raise)."""
    root = tmp_path / "HSS-IAD"
    images = {}
    for cls in CLASSES:
        entries = []
        for name, label, side in [
            ("g1", "good", "dev"),
            ("d1", "defective", "dev"),
            ("h1", "defective", "holdout"),
        ]:
            if side == "dev":
                _save_image(root / cls / "test" / label / f"{name}.jpg")
            if name == "d1":
                _save_mask(
                    root / cls / "ground_truth" / "defective" / "d1_mask.png",
                    [(8, 24, 8, 24), (30, 40, 30, 40)],
                )
            entries.append({"id": f"{cls}/test/{label}/{name}.jpg", "label": label, "set": side})
        images[cls] = sorted(entries, key=lambda e: e["id"])
    doc = {
        "format_version": 1,
        "classes": list(CLASSES),
        "sets": ["dev", "holdout"],
        "labels": ["good", "defective"],
        "images": images,
    }
    doc["sha256"] = document_hash(doc)
    split = tmp_path / "split.json"
    split.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    return {"root": root, "split": split, "tmp": tmp_path, "sha": doc["sha256"]}


def test_only_dev_defective_ids_are_read(world, monkeypatch):
    opened = []
    real = ml.read_mask

    def spy(path):
        opened.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(ml, "read_mask", spy)
    res = load_dev_defective(world["root"], world["split"])
    assert [r.image_id for r in res] == [f"{c}/test/defective/d1.jpg" for c in CLASSES]
    assert opened == ["d1_mask.png"] * len(CLASSES)  # no h1 mask, no good-image mask
    assert all(r.n_regions == 2 for r in res)


def test_a_tampered_split_is_refused(world):
    text = world["split"].read_text(encoding="utf-8").replace("holdout", "dev", 1)
    world["split"].write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_dev_defective(world["root"], world["split"])


def test_module_has_no_holdout_code_path():
    src = Path(ml.__file__).read_text(encoding="utf-8")
    assert "allow_holdout" not in src
    assert "CastingDataset" not in src
    assert '"holdout"' not in src


# --- the report -----------------------------------------------------------------------------


def test_report_is_deterministic_and_has_no_path(world):
    res = load_dev_defective(world["root"], world["split"])
    a = render_report(res, world["sha"])
    b = render_report(list(reversed(res)), world["sha"])
    assert a == b
    assert str(world["tmp"]) not in a
    assert world["sha"] in a
    assert "Pixel evaluation grid: 256" in a
    assert "pooled" in a and "Casting_class1" in a


def test_report_states_native_grid_and_replicates(world):
    imgs = [_img("a", "Casting_class1", [4], [True])]
    text = render_report(imgs, "0" * 64)
    assert "Pixel evaluation grid: 1024" in text
    assert "200 [A]" in text
    assert "36.5714" in text  # 14 * 1024 / 392


def test_main_writes_a_byte_identical_report(world, capsys):
    out = world["tmp"] / "out" / "report.md"
    args = [str(world["root"]), str(world["split"]), str(out)]
    assert ml.main(args) == 0
    first = out.read_bytes()
    assert ml.main(args) == 0
    assert out.read_bytes() == first
    assert "grid verdict 256" in capsys.readouterr().out


def test_main_usage(capsys):
    assert ml.main([]) == 2
