"""Offline demo (synthetic images and maps; no dataset, no GPU)."""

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
from project1.viz import demo

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "round0.yaml"
SIZE = (600, 600)
RUN_ID = "synthetic-run"


def _make(tmp_path: Path):
    """Three classes, each with one found defect, one missed defect and one good image."""
    data, run = tmp_path / "data", tmp_path / "run"
    cfg = load_config(CONFIG)
    rng = np.random.default_rng(0)
    entries, rows, maps = {}, [], {}
    for c in (1, 2, 3):
        cls = f"Casting_class{c}"
        entries[cls] = []
        for label, name, score in (
            ("defective", "found", 0.9 - c / 100),
            ("defective", "missed", 0.1 + c / 100),
            ("good", "clean", 0.3 + c / 100),
        ):
            image_id = f"{cls}/test/{label}/{name}{c}.jpg"
            entries[cls].append({"id": image_id, "label": label, "set": "dev"})
            (data / image_id).parent.mkdir(parents=True, exist_ok=True)
            pixels = rng.normal(120, 12, (*SIZE[::-1], 3)).clip(0, 255).astype(np.uint8)
            amap = rng.uniform(0.0, 0.1, (256, 256)).astype(np.float32)
            if label == "defective":
                mask = np.zeros(SIZE[::-1], np.uint8)
                mask[200:216, 300:316] = 255
                pixels[mask > 0] = 30
                target = demo.mask_path_for(data, image_id)
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(target)
            # "found": peak on the defect; "missed" and good: peak far from it.
            y, x = (88, 131) if name == "found" else (220, 30)
            amap[y - 3 : y + 4, x - 3 : x + 4] = score
            Image.fromarray(pixels).save(data / image_id)
            maps[image_id] = amap
            rows.append((image_id, cls, int(label == "defective"), score))
    holdout = "Casting_class1/test/good/secret.jpg"
    entries["Casting_class1"].append({"id": holdout, "label": "good", "set": "holdout"})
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
            ScoreRow(
                image_id=i,
                class_=cls,
                label=label,
                scores={a: float(s) for a in cfg.aggregations},
            )
            for i, cls, label, s in rows
        ],
    )
    write_scores(run / "scores.json", scores, split=split)
    ids = sorted(maps)
    write_maps(
        run,
        ProvenanceBase(**provenance),
        ids,
        np.stack([maps[i] for i in ids]),
        split=split,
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
    return data, run, split_file


def _args(tmp_path, data, run, split_file, *extra):
    return [
        "--run-dir", str(run), "--data", str(data), "--split", str(split_file),
        "--config", str(CONFIG), "--out", str(tmp_path / "demo_out"), *extra,
    ]  # fmt: skip


def test_peak_and_near():
    amap = np.zeros((256, 256), np.float32)
    amap[0, 0] = 1.0
    assert demo.peak_of(amap, (512, 1024)) == (1, 2)
    mask = np.zeros((100, 100), bool)
    mask[50, 50] = True
    assert demo.is_near(mask, (53, 50))  # radius 3 px at 3 % of 100
    assert not demo.is_near(mask, (54, 50))
    assert not demo.is_near(np.zeros((10, 10), bool), (0, 0))


def test_defect_region_largest_or_nearest_to_the_peak():
    mask = np.zeros((100, 100), bool)
    mask[0:4, 0:4] = True  # 16 px, top-left
    mask[60:62, 80:90] = True  # 20 px, the largest
    mask[90:92, 10:12] = True  # 4 px, bottom-left
    assert demo.defect_region(mask) == ((85, 61), 10)
    assert demo.defect_region(mask, (12, 95)) == ((11, 91), 2)  # nearest, not largest
    assert demo.defect_region(mask, (2, 2)) == ((2, 2), 4)  # inside a component
    tie = np.zeros((10, 10), bool)
    tie[5, 0] = tie[5, 8] = True  # both 4 px from (4, 5): first label wins
    assert demo.defect_region(tie, (4, 5)) == ((0, 5), 1)


def test_zoom_box_stays_inside_the_image():
    assert demo.zoom_box((100, 80), (0, 0), 20) == (0, 0, 20, 20)
    assert demo.zoom_box((100, 80), (99, 79), 20) == (80, 60, 100, 80)
    assert demo.zoom_box((100, 80), (50, 40), 500) == (10, 0, 90, 80)


def test_overlay_leaves_values_below_vmin_unchanged():
    rgb = Image.new("RGB", (32, 32), (100, 100, 100))
    low = demo.overlay(rgb, np.zeros((256, 256), np.float32), 0.5, 1.0)
    assert np.array_equal(np.asarray(low), np.asarray(rgb))
    high = demo.overlay(rgb, np.ones((256, 256), np.float32), 0.5, 1.0)
    assert np.asarray(high)[0, 0, 0] > np.asarray(high)[0, 0, 2]  # red at the top of the scale


def test_build_selects_declared_examples_and_writes_files(tmp_path):
    data, run, split_file = _make(tmp_path)
    cases, _, _, aggregation = demo.load_cases(run, data, split_file, CONFIG, None)
    assert aggregation == load_config(CONFIG).aggregations[0]
    chosen = demo.select(cases)
    assert [Path(c.image_id).stem for c in chosen["hit"]] == ["found1", "found2", "found3"]
    assert [Path(c.image_id).stem for c in chosen["miss"]] == ["missed1", "missed2"]
    assert [Path(c.image_id).stem for c in chosen["good"]] == ["clean3", "clean1"]

    demo.main(_args(tmp_path, data, run, split_file))
    out = tmp_path / "demo_out"
    for name in ("index.html", "hero.gif", "cv_still_1.png", "contact_sheet.png", "miss_1.gif"):
        assert (out / name).stat().st_size > 0
    with Image.open(out / "hero.gif") as gif:
        assert gif.n_frames > 10
        assert gif.size[0] == demo.GIF_WIDTH
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "Quality metrics: pending" in page
    assert "Localization examples" in page and "no threshold is set" in page
    assert "Low-scored defective images" in page
    assert "Detected defects" not in page and "Missed or weak" not in page
    assert "http://" not in page and "https://" not in page  # opens offline


def test_hero_starts_with_the_last_frame_of_its_first_case():
    def clip(*colours):
        return [(Image.new("RGB", (4, 4), c), 100 + n) for n, c in enumerate(colours)]

    first, second = clip((1, 0, 0), (2, 0, 0), (3, 0, 0)), clip((0, 1, 0), (0, 2, 0))
    frames = demo.hero_frames([first, second])
    assert len(frames) == 1 + len(first) + len(second)
    assert frames[0] is first[-1]
    assert frames[1:] == first + second
    assert demo.hero_frames([]) == []


def test_hero_gif_first_frame_equals_last_frame_of_hit_1(tmp_path):
    data, run, split_file = _make(tmp_path)
    demo.main(_args(tmp_path, data, run, split_file))
    out = tmp_path / "demo_out"
    with Image.open(out / "hit_1.gif") as hit, Image.open(out / "hero.gif") as hero:
        hit.seek(hit.n_frames - 1)
        last = np.asarray(hit.convert("RGB"))
        hero.seek(0)
        assert np.array_equal(np.asarray(hero.convert("RGB")), last)


def test_metric_table_is_shown_as_given(tmp_path):
    data, run, split_file = _make(tmp_path)
    table = tmp_path / "metrics.csv"
    table.write_text("metric,value\nI-AUROC,<0.5>\n", encoding="utf-8")
    demo.main(_args(tmp_path, data, run, split_file, "--metrics-csv", str(table)))
    page = (tmp_path / "demo_out" / "index.html").read_text(encoding="utf-8")
    assert "&lt;0.5&gt;" in page and "pending" not in page


def test_hand_picked_examples_are_checked(tmp_path):
    data, run, split_file = _make(tmp_path)
    with pytest.raises(ValueError, match="not near the defect"):
        demo.main(_args(tmp_path, data, run, split_file, "--hit", "missed1"))
    with pytest.raises(ValueError, match="wrong ground-truth label"):
        demo.main(_args(tmp_path, data, run, split_file, "--miss", "clean1"))
    with pytest.raises(ValueError, match="matches 0 dev images"):
        demo.main(_args(tmp_path, data, run, split_file, "--good", "secret"))


def test_holdout_id_in_scores_is_refused(tmp_path):
    data, run, split_file = _make(tmp_path)
    path = run / "scores.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["rows"][0]["image_id"] = "Casting_class1/test/good/secret.jpg"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ContractError):
        demo.load_cases(run, data, split_file, CONFIG, None)
