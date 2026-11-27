"""Integration tier: two synthetic run-ids -> evaluate -> compare -> leaderboard (CPU only).

CPU only, everything in a temp directory: split, images, masks, maps, scores, training metadata,
inference and training records are built here (test-only values). The stages are the real ones:
``score_cell.score`` (metric tables), ``compare.compare`` (paired differences) and
``leaderboard.build`` / ``render_md`` (the leaderboard), each reading the previous stage's files.
Few bootstrap replicates, for speed.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from project1.core.config import config_hash, load_config
from project1.core.contracts import (
    MAP_GRID,
    SCORES_FILE,
    InferenceMetadata,
    ProvenanceBase,
    ScoreRow,
    ScoresFile,
    TrainMetadata,
    checkpoint_dir,
    checkpoint_relpath,
    output_dir,
    write_maps,
    write_scores,
    write_train_metadata,
)
from project1.core.contracts.paths import RUN_METADATA_FILE
from project1.core.contracts.provenance import dump_model
from project1.core.split import CLASSES, FORMAT_VERSION, document_hash
from project1.ops.tracking import create_experiment
from project1.pipeline import compare as cmp
from project1.pipeline import leaderboard as lb
from project1.pipeline import score_cell as sc

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "round0.yaml"
CONFIG = load_config(CONFIG_PATH)
RUNS = ("baseline392-20260101T000000Z-l4-small", "r0s392-20260101T000000Z-l4-small")  # test-only
N_PER_STRATUM = 3  # test-only
NATIVE = 64  # test-only
SHA40 = "e" * 40  # test-only
N_REPLICATES = 8  # test-only

pytestmark = pytest.mark.filterwarnings("ignore:.*bootstrap replicates.*:RuntimeWarning")


def _ids() -> list[tuple[str, str, str]]:
    return sorted(
        (f"{c}/test/{lab}/{lab[0]}{k}.png", c, lab)
        for c in CLASSES
        for lab in ("good", "defective")
        for k in range(N_PER_STRATUM)
    )


def _world(tmp: Path) -> dict:
    rng = np.random.default_rng(1)  # test-only seed
    data, runs = tmp / "HSS-IAD", tmp / "runs"
    ids = _ids()
    images: dict = {c: [] for c in CLASSES}
    for image_id, cls, label in ids:
        images[cls].append({"id": image_id, "label": label, "set": "dev"})
    doc = {"classes": list(CLASSES), "format_version": FORMAT_VERSION, "images": images}
    doc["sha256"] = document_hash(doc)
    split = tmp / "split.json"
    split.write_text(json.dumps(doc), encoding="utf-8")
    boxes = {}
    for i, (image_id, cls, label) in enumerate(ids):
        path = data / image_id
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (NATIVE, NATIVE)).save(path)
        if label == "defective":
            y, x = (int(v) for v in rng.integers(4, NATIVE - 12, size=2))
            side = 2 + i % 6
            mask = np.zeros((NATIVE, NATIVE), dtype=np.uint8)
            mask[y : y + side, x : x + side] = 255
            mpath = data / cls / "ground_truth" / "defective" / f"{Path(image_id).stem}_mask.png"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(mpath)
            boxes[i] = (y, x, side)
    chash = config_hash(CONFIG)
    infer_dir, train_dir = tmp / "infer", tmp / "train"
    for n, run_id in enumerate(RUNS):
        maps = rng.random((len(ids), MAP_GRID, MAP_GRID), dtype=np.float32)
        scale = MAP_GRID // NATIVE
        for i, (y, x, side) in boxes.items():  # the second run has a stronger defect signal
            maps[i, y * scale : (y + side) * scale, x * scale : (x + side) * scale] += 0.3 + 0.4 * n
        prov = ProvenanceBase(
            run_id=run_id,
            resolution=CONFIG.resolutions[0],
            config_hash=chash,
            split_hash=doc["sha256"],
        )
        directory = output_dir(run_id, 1, runs)
        write_maps(directory, prov, [i for i, _, _ in ids], maps, split=doc)
        rows = [
            ScoreRow(
                image_id=image_id,
                class_=cls,
                label=int(label == "defective"),
                scores={
                    a: float(maps[i].max()) + 0.01 * k for k, a in enumerate(CONFIG.aggregations)
                },
            )
            for i, (image_id, cls, label) in enumerate(ids)
        ]
        scores = ScoresFile(**prov.model_dump(), aggregations=list(CONFIG.aggregations), rows=rows)
        write_scores(directory / SCORES_FILE, scores, split=doc)
        train = TrainMetadata(
            **prov.model_dump(),
            submodule_commit=SHA40,
            git_commit=SHA40,
            git_dirty=False,
            seed=9,
            backbone="test-only",
            steps=1,
            gpu_type="L4",
            price_usd_per_second=0.0,
            cuda_alloc_conf="",
            wall_seconds=0.0,
            gpu_hours=0.0,
            cost_usd=0.5 + n,
            checkpoint=checkpoint_relpath(run_id),
        )
        write_train_metadata(checkpoint_dir(run_id, runs) / RUN_METADATA_FILE, train)
        inference = InferenceMetadata(
            **prov.model_dump(),
            attempt=1,
            git_commit=SHA40,
            git_dirty=False,
            gpu_type="L4",
            price_usd_per_second=0.0,
            cuda_alloc_conf="",
            n_images=len(ids),
            latency_median_seconds=0.02 + 0.01 * n,
            peak_vram_gib=0.2,
            wall_seconds=1.0,
            gpu_hours=0.0,
            cost_usd=0.0,
        )
        record = {
            "ok": True,
            "attempt": 1,
            "run_id": run_id,
            "read_back": {"inference_metadata": dump_model(inference)},
            "train_metadata": dump_model(train),
        }
        infer_dir.mkdir(exist_ok=True)
        (infer_dir / f"{run_id}.launch-1.json").write_text(json.dumps(record), encoding="utf-8")
        train_dir.mkdir(exist_ok=True)
        (train_dir / f"{run_id}.json").write_text(
            json.dumps({"job": "train", "run_id": run_id, "cost_usd_upper": 1.0 + n}),
            encoding="utf-8",
        )
    store = tmp / "mlruns"
    create_experiment(store)
    return {"data": data, "runs": runs, "split": split, "store": store, "doc": doc,
            "infer": infer_dir, "train": train_dir}  # fmt: skip


def test_evaluate_compare_leaderboard(tmp_path, monkeypatch):
    w = _world(tmp_path)
    tables, compare_dir = tmp_path / "score_cell", tmp_path / "compare"
    for run_id in RUNS:  # evaluate
        sc.score(
            run_id,
            1,
            list(CONFIG.aggregations),
            config_path=CONFIG_PATH,
            split_path=w["split"],
            data_root=w["data"],
            runs_root=w["runs"],
            out=tables,
            tracking_path=w["store"],
            n_replicates=N_REPLICATES,
        )
    monkeypatch.setattr(
        cmp, "paired_diffs", functools.partial(cmp.paired_diffs, n_replicates=N_REPLICATES)
    )
    cmp.compare(  # compare: the run with the stronger signal is A
        RUNS[1],
        RUNS[0],
        attempt_a=1,
        attempt_b=1,
        config_path=CONFIG_PATH,
        split_path=w["split"],
        data_root=w["data"],
        runs_root=w["runs"],
        out=compare_dir,
        workers=1,
    )
    kw = dict(tables_dir=tables, infer_dir=w["infer"], train_dirs=[w["train"]],
              compare_dir=compare_dir)  # fmt: skip
    doc = lb.build(CONFIG, w["doc"]["sha256"], **kw)  # leaderboard
    md = lb.render_md(doc)
    assert md == lb.render_md(lb.build(CONFIG, w["doc"]["sha256"], **kw))  # deterministic

    run_rows = [r for r in doc["rows"] if r["run_id"]]
    assert [(r["run_id"], r["aggregation"]) for r in run_rows] == [
        (run, agg) for run in RUNS for agg in CONFIG.aggregations
    ]
    assert sum(1 for r in doc["rows"] if r.get("status") == lb.NOT_RUN) == len(CONFIG.aggregations)
    for r in run_rows:  # every metric cell comes from the metric table written by evaluate
        table = json.loads((tables / r["run_id"] / f"{r['aggregation']}.json").read_text())
        estimate = next(x["estimate"] for x in table["rows"] if x["metric"] == "I-AUROC"
                        and x["scope"] == "pooled")  # fmt: skip
        assert r["metrics"]["I-AUROC"].sources[0][2] == estimate
    assert r["latency_ms"].text == "30.0" and r["train_cost_upper_usd"].text == "2.00"
    assert doc["paired"] and all(p["run_a"] == RUNS[1] for p in doc["paired"])
    assert all(p["interval"] in ("excludes 0", "includes 0") for p in doc["paired"])
    assert "best" not in md.lower() and "better" not in md.lower()
