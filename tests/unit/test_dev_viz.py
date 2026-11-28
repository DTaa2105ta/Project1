"""Per-image dev visualisation (synthetic images and maps; no dataset, no GPU, no torch)."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from project1.core.config import config_hash, load_config
from project1.core.contracts import (
    ContractError,
    InferenceMetadata,
    ProvenanceBase,
    ScoreRow,
    ScoresFile,
    write_inference_metadata,
    write_maps,
    write_scores,
)
from project1.core.contracts.paths import INFERENCE_METADATA_FILE
from project1.core.split import document_hash
from project1.viz import demo, dev_viz

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "round0.yaml"
SIZE = (256, 256)  # native image size: 1 native pixel per map cell keeps the boxes exact
RUN_ID = "synthetic-run"


def _make(tmp_path: Path, extra_ids=()):
    """Per class: one defective image (a hot 8x8 block on its 16x16 defect) and two good ones."""
    data, run = tmp_path / "data", tmp_path / "run"
    cfg = load_config(CONFIG)
    rng = np.random.default_rng(0)
    entries, rows, maps = {}, [], {}
    for c in (1, 2, 3):
        cls = f"Casting_class{c}"
        entries[cls] = []
        for label, name in (("defective", "d"), ("good", "g1"), ("good", "g2")):
            image_id = f"{cls}/test/{label}/{name}{c}.png"
            entries[cls].append({"id": image_id, "label": label, "set": "dev"})
            (data / image_id).parent.mkdir(parents=True, exist_ok=True)
            pixels = rng.integers(80, 160, (*SIZE[::-1], 3), dtype=np.uint8)
            amap = rng.uniform(0.0, 0.1, SIZE[::-1]).astype(np.float32)
            if label == "defective":
                mask = np.zeros(SIZE[::-1], np.uint8)
                mask[100:116, 40:56] = 255  # region 1: hot inside
                mask[200:204, 200:204] = 255  # region 2: cold
                target = demo.mask_path_for(data, image_id)
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(target)
                amap[104:112, 44:52] = 0.9
                amap[200:204, 200:204] = 0.0
            Image.fromarray(pixels).save(data / image_id)
            maps[image_id] = amap
            rows.append((image_id, cls, int(label == "defective"), float(amap.max())))
    for image_id in extra_ids:  # a holdout entry, never written as an image
        entries["Casting_class1"].append({"id": image_id, "label": "good", "set": "holdout"})
    split = {"format_version": 1, "classes": list(entries), "images": entries}
    split["sha256"] = document_hash(split)
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps(split), encoding="utf-8")
    provenance = {
        "run_id": RUN_ID,
        "resolution": 392,
        "config_hash": config_hash(cfg),
        "split_hash": split["sha256"],
    }
    scores = ScoresFile(
        **provenance,
        aggregations=list(cfg.aggregations),
        rows=[
            ScoreRow(image_id=i, class_=k, label=lab, scores={a: s for a in cfg.aggregations})
            for i, k, lab, s in rows
        ],
    )
    write_scores(run / "scores.json", scores, split=split)
    ids = sorted(maps)
    write_maps(
        run, ProvenanceBase(**provenance), ids, np.stack([maps[i] for i in ids]), split=split
    )
    meta = InferenceMetadata(
        **provenance,
        attempt=1,
        git_commit="a" * 40,
        git_dirty=False,
        gpu_type="L4",
        price_usd_per_second=0.0,
        cuda_alloc_conf="x",
        n_images=len(ids),
        latency_median_seconds=0.02,
        peak_vram_gib=0.2,
        wall_seconds=1.0,
        gpu_hours=0.001,
        cost_usd=0.001,
    )
    write_inference_metadata(run / INFERENCE_METADATA_FILE, meta)
    return data, run, split_file, maps


def _run(tmp_path, data, run, split_file):
    out = tmp_path / "out"
    dev_viz.main(
        [
            "--run-dir", str(run), "--data", str(data), "--split", str(split_file),
            "--config", str(CONFIG), "--out", str(out),
            "--launch-records", str(tmp_path / "none"),
        ]
    )  # fmt: skip
    return out / RUN_ID


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("devviz")
    data, run, split_file, maps = _make(tmp_path)
    return _run(tmp_path, data, run, split_file), maps


def test_folder_layout_every_image_and_every_file(built):
    root, maps = built
    assert {p.name for p in root.iterdir() if p.is_file()} == {
        "manifest.json",
        "summary.csv",
        "index.html",
        "README.txt",
    }
    folders = sorted(p for p in root.glob("class*/*") if p.is_dir())
    assert len(folders) == len(maps) == 9
    for f in folders:
        expected = set(dev_viz.IMAGE_FILES)
        if f.name.startswith("defective_"):
            expected |= set(dev_viz.DEFECTIVE_ONLY_FILES)
        assert {p.name for p in f.iterdir()} == expected, f
    assert (root / "class2" / "defective_d2").is_dir()
    assert (root / "class3" / "good_g13").is_dir()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_images"] == 9
    assert manifest["counts"]["Casting_class1"] == {"good": 2, "defective": 1}
    html = (root / "index.html").read_text(encoding="utf-8")
    assert "class1/defective_d1/panel.png" in html and "file:" not in html


def test_raw_map_saved_unchanged(built):
    root, maps = built
    saved = np.load(root / "class1" / "defective_d1" / "anomaly_map_256.npy")
    assert saved.dtype == np.float32
    np.testing.assert_array_equal(saved, maps["Casting_class1/test/defective/d1.png"])


def test_fixed_run_scale_is_used_for_heatmap(built):
    root, maps = built
    vmin, vmax = np.percentile(np.stack(list(maps.values())), [90, 99.9])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["colour_scale"]["vmin"] == pytest.approx(vmin)
    assert manifest["colour_scale"]["vmax"] == pytest.approx(vmax)
    amap = maps["Casting_class2/test/good/g12.png"]
    heat = np.asarray(Image.open(root / "class2" / "good_g12" / "heatmap.png").convert("RGB"))
    r, c = 30, 70  # map cell -> pixel of the 512 px image at (pad 12, top 40), 2 px per cell
    expected = dev_viz.colourise(np.array([(amap[r, c] - vmin) / (vmax - vmin)]))[0]
    np.testing.assert_array_equal(heat[40 + 2 * r, 12 + 2 * c], expected)


def test_threshold_regions_and_boxes():
    amap = np.zeros((256, 256), np.float32)
    amap[10:14, 20:30] = 0.8
    amap[100, 100] = 0.6
    regions = dev_viz.regions_of(amap >= 0.5, amap)
    assert [r.bbox for r in regions] == [(20, 10, 30, 14), (100, 100, 101, 101)]
    assert [r.area_px for r in regions] == [40, 1]
    assert regions[0].max_value == pytest.approx(0.8)
    assert dev_viz.to_native_box((20, 10, 30, 14), 256, (1024, 512)) == (80, 20, 120, 28)
    good = np.zeros((2, 10, 10), np.float32)
    good[0, 0, :] = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]  # 200 pixels, 10 non-zero
    (t,) = dev_viz.pixel_thresholds(good, [0.01])
    assert t.threshold == pytest.approx(9.0) and t.achieved_fpr == pytest.approx(0.01)
    assert t.as_dict()["rule"] == "pixel-FPR 1% on dev good images (in-sample)"


def test_gt_hit_and_overlap_logic():
    amap = np.zeros((256, 256), np.float32)
    amap[50:52, 50:52] = 1.0  # inside ground-truth region A
    amap[200, 10] = 0.7  # alone, no ground truth there
    gt = np.zeros((256, 256), np.uint8)
    gt[48:56, 48:56] = 1  # region A
    gt[150:152, 150:152] = 1  # region B: map 0 inside
    thresholds = [
        dev_viz.PixelThreshold(0.01, 0.9, 0.01),
        dev_viz.PixelThreshold(0.05, 0.5, 0.05),
    ]
    pred, gts, masks = dev_viz.region_records(amap, gt, thresholds, (256, 256), 14 * 256 / 392)
    assert [r["overlaps_gt"] for r in pred["pixel_fpr_0.01"]] == [True]
    assert [r["overlaps_gt"] for r in pred["pixel_fpr_0.05"]] == [True, False]
    assert [g["hit"] for g in gts] == [
        {"pixel_fpr_0.01": True, "pixel_fpr_0.05": True},
        {"pixel_fpr_0.01": False, "pixel_fpr_0.05": False},
    ]
    # 64 px / (14 * 256 / 392 px)^2 = 64 / 83.59 = 0.766 patches
    assert gts[0]["size_patches_392"] == pytest.approx(0.7656, abs=1e-4)
    assert gts[0]["size_bucket"] == "<1"
    assert masks[0.01].sum() == 4
    pred_good, gts_good, _ = dev_viz.region_records(amap, None, thresholds, (256, 256), 9.0)
    assert gts_good == [] and pred_good["pixel_fpr_0.05"][0]["overlaps_gt"] is None


def test_size_bucket_lower_edge_inclusive_and_rank():
    assert [dev_viz.size_bucket(s) for s in (0.5, 1, 1.99, 2, 4, 9)] == [
        "<1",
        "1-2",
        "1-2",
        "2-4",
        ">=4",
        ">=4",
    ]
    assert dev_viz.higher_than(0.5, [0.1, 0.5, 0.7]) == 1  # ties are not counted


def test_result_json_schema(built):
    root, _ = built
    result = json.loads((root / "class1" / "defective_d1" / "result.json").read_text("utf-8"))
    assert tuple(result) == dev_viz.RESULT_KEYS
    assert result["label"] == {"value": 1, "name": "defective"}
    assert set(result["scores"]) == {"top_1pct", "top_0.1pct", "max"}
    assert set(result["thresholds"]) == {"pixel_fpr_0.05", "pixel_fpr_0.01"}
    assert result["rank_among_dev_good"]["top_1pct"] == {"higher_than": 6, "n_dev_good": 6}
    assert result["peak"]["inside_gt"] is True and result["peak"]["grid_xy"] == [44, 104]
    assert len(result["gt_regions"]) == 2
    assert [g["hit"]["pixel_fpr_0.01"] for g in result["gt_regions"]] == [True, False]
    for key in ("run_id", "checkpoint_sha256", "config_hash", "split_hash"):
        assert key in result["provenance"]
    text = json.dumps(result).lower()
    for word in ("detected", '"ok"', '"ng"'):
        assert word not in text


def test_holdout_id_is_refused(tmp_path):
    secret = "Casting_class1/test/good/secret.png"
    data, run, split_file, _ = _make(tmp_path, extra_ids=[secret])
    scores = json.loads((run / "scores.json").read_text(encoding="utf-8"))
    scores["rows"].append({**scores["rows"][1], "image_id": secret})
    (run / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
    with pytest.raises(ContractError, match="holdout"):
        _run(tmp_path, data, run, split_file)
    assert not (tmp_path / "out").exists()
