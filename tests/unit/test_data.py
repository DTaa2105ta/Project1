import json
import logging
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from project1.core.data import (
    CastingDataset,
    HoldoutAccessError,
    check_resolution,
    resize_image,
    resize_mask,
)
from project1.core.split import CLASSES, document_hash

NATIVE = 64  # synthetic images are tiny; the real ones are 1024


def _save_image(path: Path, value: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((NATIVE, NATIVE, 3), value, dtype=np.uint8)).save(path)


def _save_mask(path: Path, box: tuple[int, int, int, int] | None, size: int = NATIVE) -> None:
    """Mask file with a white box (r0, r1, c0, c1), or an all-black one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size, size), dtype=np.uint8)
    if box is not None:
        r0, r1, c0, c1 = box
        arr[r0:r1, c0:c1] = 255
    Image.fromarray(arr).save(path)


def _write_split(path: Path, images: dict, **extra) -> None:
    doc = {
        "format_version": 1,
        "classes": list(CLASSES),
        "sets": ["dev", "holdout"],
        "labels": ["good", "defective"],
        "images": images,
        **extra,
    }
    doc["sha256"] = document_hash(doc)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


@pytest.fixture
def world(tmp_path):
    """Synthetic dataset + split.

    Per class: 2 train/good; test/good a, b, c (dev, holdout, dev); test/defective d1 (dev),
    d2 (holdout). Class 1 additionally has a file on disk that is not in the split.
    """
    root = tmp_path / "HSS-IAD"
    images: dict[str, list] = {}
    for cls in CLASSES:
        for n in ("t1", "t2"):
            _save_image(root / cls / "train" / "good" / f"{n}.jpg")
        entries = []
        for name, label, side in [
            ("a", "good", "dev"),
            ("b", "good", "holdout"),
            ("c", "good", "dev"),
            ("d1", "defective", "dev"),
            ("d2", "defective", "holdout"),
        ]:
            _save_image(root / cls / "test" / label / f"{name}.jpg")
            if label == "defective":
                # 16x16 defect: survives a resize to 14 or 28 px
                _save_mask(
                    root / cls / "ground_truth" / "defective" / f"{name}_mask.png", (8, 24, 8, 24)
                )
            entries.append({"id": f"{cls}/test/{label}/{name}.jpg", "label": label, "set": side})
        images[cls] = sorted(entries, key=lambda e: e["id"])
    _save_image(root / "Casting_class1" / "test" / "good" / "stray.jpg")
    split = tmp_path / "split.json"
    _write_split(split, images)
    return {"root": root, "split": split, "images": images, "log": tmp_path / "holdout.jsonl"}


def make(world, subset, resolution=28, **kw):
    kw.setdefault("holdout_log", world["log"])
    return CastingDataset(world["root"], world["split"], subset, resolution, **kw)


# --- counts, ids, order ---------------------------------------------------------------------


def test_counts_per_subset_match_split_and_train_folders(world):
    assert len(make(world, "train")) == 3 * 2
    assert len(make(world, "dev")) == 3 * 3  # a, c, d1 per class
    assert len(make(world, "holdout", allow_holdout=True)) == 3 * 2  # b, d2 per class


def test_train_is_all_good_with_zero_masks(world):
    ds = make(world, "train")
    assert {tuple(i.split("/")[1:3]) for i in ds.ids} == {("train", "good")}
    for i in range(len(ds)):
        item = ds.get_arrays(i)
        assert item["label"] == 0 and not item["mask"].any()


def test_ids_are_sorted_and_independent_of_split_file_order(world, tmp_path):
    shuffled = {c: list(reversed(v)) for c, v in world["images"].items()}
    other = tmp_path / "split_reversed.json"
    _write_split(other, shuffled)
    a = make(world, "dev").ids
    b = CastingDataset(world["root"], other, "dev", 28).ids
    assert a == b == sorted(a)
    assert a == [
        f"{c}/test/{lbl}/{n}.jpg"
        for c in CLASSES
        for lbl, n in [("defective", "d1"), ("good", "a"), ("good", "c")]
    ]


def test_dev_and_holdout_are_disjoint_and_never_cross(world):
    dev = set(make(world, "dev").ids)
    hold = set(make(world, "holdout", allow_holdout=True).ids)
    assert not dev & hold
    assert all(i.endswith(("/a.jpg", "/c.jpg", "/d1.jpg")) for i in dev)


# --- items, resizing ------------------------------------------------------------------------


def test_item_fields_shapes_and_labels(world):
    ds = make(world, "dev", resolution=28)
    by_id = {s.id: i for i, s in enumerate(ds.samples)}
    good = ds.get_arrays(by_id["Casting_class2/test/good/a.jpg"])
    bad = ds.get_arrays(by_id["Casting_class2/test/defective/d1.jpg"])
    assert good["image"].shape == (3, 28, 28) and good["image"].dtype == np.float32
    assert good["mask"].shape == (1, 28, 28) and good["mask"].dtype == np.uint8
    assert good["label"] == 0 and bad["label"] == 1
    assert good["class_name"] == bad["class_name"] == "Casting_class2"
    assert good["id"] == "Casting_class2/test/good/a.jpg"
    assert np.allclose(good["image"], 100 / 255)  # constant image stays constant, in [0, 1]


def test_good_masks_all_zero_and_defective_masks_positive_after_resize(world):
    ds = make(world, "dev", resolution=14)  # smallest tested resolution
    for i, s in enumerate(ds.samples):
        mask = ds.get_arrays(i)["mask"]
        assert set(np.unique(mask)) <= {0, 1}
        assert (mask.any()) == (s.label == 1)
    assert ds.empty_mask_ids == ()


def test_resize_mask_rule_hand_computed():
    # 28 -> 14 (scale 2): output pixel 1 sees source columns 1..4 with triangle weights
    # [.125, .375, .375, .125]. A 2x2 block on source rows/cols 2..3 gets 0.75 per axis, so
    # 0.75 * 0.75 = 0.5625 >= 0.5 -> on; its neighbours get 0.125 / 0.143 -> off.
    m = np.zeros((28, 28), dtype=bool)
    m[2:4, 2:4] = True
    out = resize_mask(m, 14)
    assert out.dtype == np.uint8
    assert out.sum() == 1 and out[1, 1] == 1


def test_resize_mask_drops_a_single_native_pixel_and_stays_binary():
    m = np.zeros((28, 28), dtype=bool)
    m[10, 10] = True
    assert not resize_mask(m, 14).any()
    big = np.zeros((28, 28), dtype=bool)
    big[4:20, 4:20] = True
    assert set(np.unique(resize_mask(big, 14))) <= {0, 1}


def test_resize_image_is_chw_unit_range():
    img = Image.fromarray(np.arange(NATIVE * NATIVE * 3, dtype=np.uint8).reshape(NATIVE, NATIVE, 3))
    out = resize_image(img, 28)
    assert out.shape == (3, 28, 28) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_empty_mask_after_resize_is_reported_not_dropped(world, caplog):
    cls = "Casting_class3"
    _save_mask(world["root"] / cls / "ground_truth" / "defective" / "d1_mask.png", (10, 11, 10, 11))
    with caplog.at_level(logging.WARNING, logger="project1.core.data"):
        ds = make(world, "dev", resolution=14)
    bad_id = f"{cls}/test/defective/d1.jpg"
    assert ds.empty_mask_ids == (bad_id,)
    assert bad_id in caplog.text
    assert len(ds) == 9 and bad_id in ds.ids  # still there
    assert ds.get_arrays(ds.ids.index(bad_id))["label"] == 1


# --- errors ---------------------------------------------------------------------------------


def test_defective_image_without_mask_names_the_id(world):
    (world["root"] / "Casting_class2" / "ground_truth" / "defective" / "d1_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match=r"Casting_class2/test/defective/d1\.jpg.*mask"):
        make(world, "dev")


def test_mask_size_differing_from_image_names_the_id(world):
    _save_mask(
        world["root"] / "Casting_class1" / "ground_truth" / "defective" / "d1_mask.png",
        (8, 24, 8, 24),
        size=NATIVE * 2,
    )
    with pytest.raises(ValueError, match=r"Casting_class1/test/defective/d1\.jpg.*size"):
        make(world, "dev")


def test_split_id_without_file_names_the_id(world):
    (world["root"] / "Casting_class3" / "test" / "good" / "c.jpg").unlink()
    with pytest.raises(FileNotFoundError, match=r"Casting_class3/test/good/c\.jpg"):
        make(world, "dev")


def test_problem_in_the_other_set_does_not_block_dev(world):
    # d2 is a holdout image: dev must not even look at it
    (world["root"] / "Casting_class3" / "test" / "defective" / "d2.jpg").unlink()
    assert len(make(world, "dev")) == 9


def test_id_that_disagrees_with_its_label_is_rejected(world, tmp_path):
    images = json.loads(json.dumps(world["images"]))
    images["Casting_class1"][0]["label"] = "good"  # id says .../defective/...
    bad = tmp_path / "bad_split.json"
    _write_split(bad, images)
    with pytest.raises(ValueError, match=r"Casting_class1/test/defective/d1\.jpg"):
        CastingDataset(world["root"], bad, "dev", 28)


def test_file_not_in_split_is_ignored_but_logged(world, caplog):
    with caplog.at_level(logging.WARNING, logger="project1.core.data"):
        ds = make(world, "dev")
    assert "Casting_class1/test/good/stray.jpg" not in ds.ids
    assert "not in split.json" in caplog.text and "stray.jpg" in caplog.text


@pytest.mark.parametrize("bad", [0, -14, 15, 28.0, True, "28", None])
def test_resolution_must_be_a_positive_multiple_of_14(world, bad):
    with pytest.raises(ValueError, match="multiple of 14"):
        make(world, "dev", resolution=bad)


@pytest.mark.parametrize("ok", [14, 28, 56, 70, np.int64(42)])
def test_check_resolution_accepts_multiples_of_14(ok):
    assert check_resolution(ok) == int(ok)


def test_unknown_subset(world):
    with pytest.raises(ValueError, match="subset"):
        make(world, "test")


def test_split_sha256_mismatch_raises(world):
    doc = json.loads(world["split"].read_text(encoding="utf-8"))
    doc["images"]["Casting_class1"][0]["set"] = "holdout"  # edit without re-hashing
    world["split"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        make(world, "dev")
    with pytest.raises(ValueError, match="sha256"):  # also for train: the file is always checked
        make(world, "train")


def test_unsupported_split_format_version(world):
    doc = json.loads(world["split"].read_text(encoding="utf-8"))
    doc["format_version"] = 2
    doc["sha256"] = document_hash(doc)
    world["split"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="format_version"):
        make(world, "dev")


# --- holdout gate ---------------------------------------------------------------------------


def test_holdout_without_flag_raises_and_logs_nothing(world):
    with pytest.raises(HoldoutAccessError, match="holdout"):
        make(world, "holdout")
    assert not world["log"].exists()


def test_other_subsets_never_write_the_holdout_log(world):
    make(world, "train")
    make(world, "dev")
    assert not world["log"].exists()


def test_each_holdout_open_is_logged_with_count_and_timestamp(world):
    split_sha = json.loads(world["split"].read_text(encoding="utf-8"))["sha256"]
    make(world, "holdout", allow_holdout=True)
    make(world, "holdout", allow_holdout=True)
    lines = [json.loads(x) for x in world["log"].read_text(encoding="utf-8").splitlines()]
    assert [x["count"] for x in lines] == [1, 2]
    assert all(x["n_images"] == 6 and x["split_sha256"] == split_sha for x in lines)
    assert all(x["timestamp"].endswith("+00:00") for x in lines)


def test_holdout_open_is_logged_before_files_are_checked(world):
    (world["root"] / "Casting_class3" / "test" / "defective" / "d2.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        make(world, "holdout", allow_holdout=True)
    assert len(world["log"].read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize("flag", ["no", 1, "yes", None])
def test_only_literal_true_opens_the_holdout(world, flag):
    with pytest.raises(HoldoutAccessError):
        make(world, "holdout", allow_holdout=flag)
    assert not world["log"].exists()


def test_duplicate_id_in_split_raises(world, tmp_path):
    images = json.loads(json.dumps(world["images"]))
    images["Casting_class1"].append(dict(images["Casting_class1"][0]))
    dup = tmp_path / "dup_split.json"
    _write_split(dup, images)
    with pytest.raises(ValueError, match=r"Casting_class1/test/defective/d1\.jpg.*more than once"):
        CastingDataset(world["root"], dup, "dev", 28)


def test_allow_holdout_flag_is_keyword_only(world):
    with pytest.raises(TypeError):
        CastingDataset(world["root"], world["split"], "holdout", 28, True)


# --- torch (dl group, never in CPU CI) -------------------------------------------------------


@pytest.mark.dl
def test_works_with_a_standard_dataloader(world):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    ds = make(world, "dev", resolution=28)
    assert isinstance(ds, torch.utils.data.Dataset)
    first = [b["id"] for b in DataLoader(ds, batch_size=4, shuffle=False)]
    second = [b["id"] for b in DataLoader(ds, batch_size=4, shuffle=False)]
    assert first == second
    batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
    assert batch["image"].shape == (4, 3, 28, 28) and batch["image"].dtype == torch.float32
    assert batch["mask"].shape == (4, 1, 28, 28) and batch["mask"].dtype == torch.uint8
    assert batch["label"].dtype == torch.int64
    assert len(batch["id"]) == 4 and len(batch["class_name"]) == 4
    assert [i for ids in first for i in ids] == ds.ids


# ---- k2b A2m: native crops -----------------------------------------------------------------------


def test_tile_origins_k2b():
    from project1.core.data import tile_origins

    assert tile_origins(1024, 518, 259) == [0, 259, 506]
    assert tile_origins(1036, 518, 259) == [0, 259, 518]  # exact fit: no extra tile
    with pytest.raises(ValueError):
        tile_origins(500, 518, 259)


def test_native_crop_dataset_modes(world):
    from project1.core.data import NativeCropDataset

    root, split = world["root"], world["split"]
    ds = NativeCropDataset(root, split, "train", 28, mode="uniform")
    assert all(i.split("/")[1:3] == ["train", "good"] for i in ds.ids)
    item = ds.get_arrays(0, origin=(NATIVE - 28, 0))  # the last valid row origin
    assert item["image"].shape == (3, 28, 28) and item["origin"] == (NATIVE - 28, 0)
    with pytest.raises(ValueError):
        ds.get_arrays(0, origin=(NATIVE - 27, 0))  # one past the last valid origin
    centre = NativeCropDataset(root, split, "train", 28, mode="center").get_arrays(0)
    assert centre["origin"] == ((NATIVE - 28) // 2,) * 2
    full = NativeCropDataset(root, split, "dev", 28, mode="full").get_arrays(0)
    assert full["image"].shape == (3, NATIVE, NATIVE) and full["mask"].shape == (1, NATIVE, NATIVE)
    with pytest.raises(ValueError):
        ds.get_arrays(0)  # uniform needs a drawn origin
    with pytest.raises(HoldoutAccessError):
        NativeCropDataset(root, split, "holdout", 28, mode="full")
