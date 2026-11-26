"""Tests for ``project1.score_cell`` (task #22). CPU only, synthetic files in a temp directory.

No dataset, no Modal, no holdout image: the split, the images, the masks, the maps and the scores
are built here. The frozen values come from ``configs/round0.yaml`` (read, never retyped); expected
metric values come from direct calls to ``project1.metrics``. Hand-built fixtures are test-only.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from project1.core.config import load_config
from project1.core.contracts import (
    MAP_GRID,
    SCORES_FILE,
    ContractError,
    MetricRow,
    MetricTable,
    ProvenanceBase,
    ScoreRow,
    ScoresFile,
    TrainMetadata,
    checkpoint_dir,
    checkpoint_relpath,
    metric_table_paths,
    output_dir,
    read_metric_table,
    write_maps,
    write_scores,
    write_train_metadata,
)
from project1.core.contracts import scores as scores_module
from project1.core.contracts.paths import RUN_METADATA_FILE
from project1.core.data import PATCH
from project1.core.metrics import au_pro, fnr_at_fpr, i_auroc, p_ap, recall_by_size_at_targets
from project1.core.metrics.secondary import SIZE_BIN_EDGES
from project1.core.split import CLASSES, FORMAT_VERSION, document_hash
from project1.ops.tracking import create_experiment, metric_key, open_store
from project1.pipeline import score_cell as sc

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "configs" / "round0.yaml"
CONFIG = load_config(CONFIG_PATH)
RUN_ID = "baseline392-20260101T000000Z-l4-small"  # test-only
ATTEMPT = 1  # test-only
TRAIN_SEED = 9  # test-only
SHA40 = "d" * 40  # test-only
N_REPLICATES = 6  # test-only: small, for speed
N_PER_STRATUM = 3  # test-only: good and defective dev images per class
NATIVE = 64  # test-only native image side in pixels
HOLDOUT_ID = f"{CLASSES[0]}/test/good/h0.png"  # test-only holdout entry (never a real file)

# few replicates on few images leave some size groups empty in a replicate (counted as undefined)
pytestmark = pytest.mark.filterwarnings("ignore:.*bootstrap replicates.*:RuntimeWarning")


def _image_ids() -> list[tuple[str, str, str]]:
    out = []
    for cls in CLASSES:
        for label in ("good", "defective"):
            for k in range(N_PER_STRATUM):
                out.append((f"{cls}/test/{label}/{label[0]}{k}.png", cls, label))
    return sorted(out)


@pytest.fixture
def world(tmp_path: Path) -> dict:
    """Synthetic data root, split, runs mirror (maps, scores, run metadata) and MLflow store."""
    rng = np.random.default_rng(0)  # test-only seed
    data, runs = tmp_path / "HSS-IAD", tmp_path / "runs"
    ids = _image_ids()
    images: dict = {c: [] for c in CLASSES}
    for image_id, cls, label in ids:
        images[cls].append({"id": image_id, "label": label, "set": "dev"})
    images[CLASSES[0]].append({"id": HOLDOUT_ID, "label": "good", "set": "holdout"})
    doc = {"classes": list(CLASSES), "format_version": FORMAT_VERSION, "images": images}
    doc["sha256"] = document_hash(doc)
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(doc), encoding="utf-8")

    maps = rng.random((len(ids), MAP_GRID, MAP_GRID), dtype=np.float32)
    for i, (image_id, cls, label) in enumerate(ids):
        path = data / image_id
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (NATIVE, NATIVE)).save(path)
        if label == "defective":
            mask = np.zeros((NATIVE, NATIVE), dtype=np.uint8)
            y, x = rng.integers(4, NATIVE - 12, size=2)
            side = 2 + i % 6  # test-only: regions of several sizes
            mask[y : y + side, x : x + side] = 255
            mask_name = f"{Path(image_id).stem}_mask.png"
            mask_path = data / cls / "ground_truth" / "defective" / mask_name
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(mask_path)
            scale = MAP_GRID // NATIVE
            maps[i, y * scale : (y + side) * scale, x * scale : (x + side) * scale] += 0.5

    chash = sc.config_hash(CONFIG)
    prov = ProvenanceBase(
        run_id=RUN_ID, resolution=CONFIG.resolutions[0], config_hash=chash, split_hash=doc["sha256"]
    )
    directory = output_dir(RUN_ID, ATTEMPT, runs)
    sorted_ids = [i for i, _, _ in ids]
    write_maps(directory, prov, sorted_ids, maps, split=doc)
    rows = [
        ScoreRow(
            image_id=image_id,
            class_=cls,
            label=int(label == "defective"),
            scores={a: float(maps[i].max()) + 0.01 * k for k, a in enumerate(CONFIG.aggregations)},
        )
        for i, (image_id, cls, label) in enumerate(ids)
    ]
    scores = ScoresFile(**prov.model_dump(), aggregations=list(CONFIG.aggregations), rows=rows)
    write_scores(directory / SCORES_FILE, scores, split=doc)
    meta = TrainMetadata(
        **prov.model_dump(),
        submodule_commit=SHA40,
        git_commit=SHA40,
        git_dirty=False,
        seed=TRAIN_SEED,
        backbone="test-only",
        steps=1,
        gpu_type="L4",
        price_usd_per_second=0.0,
        cuda_alloc_conf="",
        wall_seconds=0.0,
        gpu_hours=0.0,
        cost_usd=0.0,
        checkpoint=checkpoint_relpath(RUN_ID),
    )
    write_train_metadata(checkpoint_dir(RUN_ID, runs) / RUN_METADATA_FILE, meta)
    store = tmp_path / "mlruns"
    create_experiment(store)
    return {
        "tmp": tmp_path,
        "data": data,
        "runs": runs,
        "split": split_path,
        "store": store,
        "directory": directory,
    }


def inputs(world: dict, aggregation: str):
    return sc.load_inputs(
        RUN_ID,
        ATTEMPT,
        aggregation,
        config=CONFIG,
        split_path=world["split"],
        data_root=world["data"],
        runs_root=world["runs"],
    )


def run_score(world: dict, aggregation, out: Path, **kw) -> tuple[MetricTable, str]:
    """``score`` of one aggregation (a name) -> (table, MLflow id); of several (a list) -> list."""
    logged = sc.score(
        RUN_ID,
        ATTEMPT,
        aggregation,
        config_path=CONFIG_PATH,
        split_path=world["split"],
        data_root=world["data"],
        runs_root=world["runs"],
        out=out,
        tracking_path=world["store"],
        n_replicates=N_REPLICATES,
        **kw,
    )
    return logged[0] if isinstance(aggregation, str) else logged


def test_recall_patch_size_is_392_px_patch_units_on_the_grid():
    assert sc.recall_patch_size(CONFIG) == PATCH * MAP_GRID / CONFIG.resolutions[0]


def test_pooled_estimates_equal_direct_metric_calls(world: dict):
    agg = CONFIG.aggregations[0]
    cell = inputs(world, agg)
    table = sc.cell_table(cell, CONFIG, n_replicates=N_REPLICATES)
    s, y, maps, masks = cell.scores[agg], cell.labels, cell.maps, cell.masks
    assert table.row(sc.I_AUROC).estimate == i_auroc(s, y)
    for name in (sc.AU_PRO_LOW, sc.AU_PRO_HIGH):
        assert table.row(name).estimate == au_pro(maps, masks, sc.au_pro_limit(name))
    for target in CONFIG.fpr_targets:
        direct = fnr_at_fpr(s, y, target)
        row = table.row(sc.fnr_name(target))
        assert (row.estimate, row.achieved_fpr) == (direct.fnr, direct.fpr)
    assert table.row(sc.P_AP).estimate == p_ap(maps, masks)
    patch = sc.recall_patch_size(CONFIG)
    targets = CONFIG.recall_by_size.pixel_fpr_targets
    for at in recall_by_size_at_targets(maps, masks, targets, patch, SIZE_BIN_EDGES):
        for group in at.recall_by_size.groups:
            row = table.row(sc.recall_name(at.pixel_fpr_target, group.low, group.high))
            assert row.n_regions == group.n_regions
            assert row.estimate == (group.recall if group.n_regions else None)
    # the masks are the native masks resized to the grid; good images have empty masks
    assert masks.shape[1:] == (MAP_GRID, MAP_GRID) and not masks[y == 0].any()
    assert all(m.any() for m in masks[y == 1])


def test_rows_scopes_counts_and_labels(world: dict):
    cell = inputs(world, CONFIG.aggregations[0])
    table = sc.cell_table(cell, CONFIG, n_replicates=N_REPLICATES)
    targets = CONFIG.recall_by_size.pixel_fpr_targets
    n_groups = len(SIZE_BIN_EDGES) + 1
    per_scope = 3 + len(CONFIG.fpr_targets) + 1 + len(targets) * n_groups
    assert len(table.rows) == per_scope * (1 + len(CLASSES))
    for row in table.rows:
        if row.scope == sc.POOLED_SCOPE:
            sel = np.ones(len(cell.labels), dtype=bool)
            assert sc.NOTE_DESCRIPTIVE not in row.note
        else:
            sel = cell.classes == row.scope
            assert sc.NOTE_DESCRIPTIVE in row.note
        assert row.n_good == np.count_nonzero(cell.labels[sel] == 0)
        assert row.n_defective == np.count_nonzero(cell.labels[sel] == 1)
        is_fnr = row.metric.startswith(sc.FNR_AT_FPR)
        assert (row.achieved_fpr is not None) == is_fnr
        is_recall = row.metric.startswith("recall@")
        assert (row.n_regions is not None) == is_recall
        secondary = is_recall or row.metric == sc.P_AP
        assert (sc.NOTE_SECONDARY in row.note) == secondary
        if is_recall:
            assert sc.NOTE_PIXEL_FPR in row.note
        if row.estimate is not None:
            assert row.ci_lower <= row.ci_upper
    pooled_recall = [r for r in table.rows if r.scope == "pooled" and r.metric.startswith("rec")]
    assert pooled_recall[0].note.count("pixel-FPR 5% (primary)") == 1
    assert "pixel-FPR 1%;" in pooled_recall[n_groups].note
    assert "(primary)" not in pooled_recall[n_groups].note


def test_aggregation_must_be_in_the_config(world: dict):
    with pytest.raises(ValueError, match="not in the config"):
        inputs(world, "mean_of_everything")


def test_a_holdout_id_is_refused_by_assert_dev_only(world: dict, monkeypatch):
    path = world["directory"] / SCORES_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    extra = dict(data["rows"][0], image_id=HOLDOUT_ID, label=0, **{"class": CLASSES[0]})
    data["rows"] = sorted([*data["rows"], extra], key=lambda r: r["image_id"])
    path.write_text(json.dumps(data), encoding="utf-8")
    seen: list[list[str]] = []
    real = scores_module.assert_dev_only

    def spy(ids, split, **kw):
        seen.append(list(ids))
        return real(ids, split, **kw)

    monkeypatch.setattr(scores_module, "assert_dev_only", spy)
    with pytest.raises(ContractError, match="holdout"):
        inputs(world, CONFIG.aggregations[0])
    assert seen and HOLDOUT_ID in seen[0]


def test_score_is_byte_identical_and_logged_to_mlflow(world: dict):
    agg = CONFIG.aggregations[0]
    outs = [world["tmp"] / "out1", world["tmp"] / "out2"]
    results = [run_score(world, agg, out) for out in outs]
    files = [metric_table_paths(out, RUN_ID, agg) for out in outs]
    for first, second in zip(files[0], files[1], strict=True):
        assert first.read_bytes() == second.read_bytes()
        text = first.read_text(encoding="utf-8")
        assert str(world["tmp"]) not in text and "\\" not in text and "\r" not in text
        assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", text)  # no wall-clock time
    assert read_metric_table(files[0][0], config_hash=None, split_hash=None) == results[0][0]
    with pytest.raises(ContractError, match="already exists"):
        run_score(world, agg, outs[0])

    client, _ = open_store(world["store"])
    run = client.get_run(results[0][1])
    assert run.data.tags["run_kind"] == sc.RUN_KIND and run.data.tags["aggregation"] == agg
    assert run.data.params["seed"] == str(TRAIN_SEED)
    assert run.data.params["bootstrap_seed"] == str(sc.BOOTSTRAP_SEED)
    assert run.data.params["bootstrap_replicates"] == str(N_REPLICATES)
    row = results[0][0].row(sc.I_AUROC)
    key = metric_key(sc.I_AUROC)
    assert run.data.metrics[key] == row.estimate
    assert run.data.metrics[key + "_ci_lower"] == row.ci_lower
    assert run.data.metrics[key + "_ci_upper"] == row.ci_upper
    scoped = metric_key(sc.P_AP, CLASSES[1])
    assert run.data.metrics[scoped] == results[0][0].row(sc.P_AP, CLASSES[1]).estimate


def test_report_is_byte_identical_and_pixel_rows_agree(world: dict):
    out = world["tmp"] / "tables"
    tables = [run_score(world, agg, out)[0] for agg in CONFIG.aggregations]
    pixel = {r.metric for r in sc.pixel_rows(tables[0])}
    image = {sc.I_AUROC, *(sc.fnr_name(t) for t in CONFIG.fpr_targets)}
    assert pixel == {r.metric for r in tables[0].rows} - image
    for t in tables[1:]:
        assert sc.pixel_rows(t) == sc.pixel_rows(tables[0])
    md = world["tmp"] / "report.md"
    kw = {"config_path": CONFIG_PATH, "split_path": world["split"]}
    g = sc.report(out, md, **kw)
    first = md.read_bytes()
    sc.report(out, md, **kw)
    assert md.read_bytes() == first
    text = first.decode("utf-8")
    assert str(world["tmp"]) not in text
    assert g == sc.gate(tables)
    verdict = "PASS" if g.passed else "FAIL"
    assert f"Gate of plan section 14 (2026-11-26): {verdict}" in text
    assert f"GATE_I_AUROC_LOWER = {sc.GATE_I_AUROC_LOWER!r}" in text
    assert f"GATE_AUPRO30_LOWER = {sc.GATE_AUPRO30_LOWER!r}" in text
    assert repr(g.aupro_lower) in text


def _table(aggregation: str, i_auroc_lower: float, aupro_lower: float) -> MetricTable:
    """Hand-built test-only table with the two gate rows."""

    def row(metric: str, lower: float) -> MetricRow:
        return MetricRow(
            metric=metric,
            scope=sc.POOLED_SCOPE,
            estimate=lower,
            ci_lower=lower,
            ci_upper=lower,
            n_good=2,
            n_defective=2,
        )

    return MetricTable(
        run_id=RUN_ID,
        resolution=CONFIG.resolutions[0],
        aggregation=aggregation,
        config_hash="a" * 64,
        split_hash="b" * 64,
        rows=[row(sc.I_AUROC, i_auroc_lower), row(sc.AU_PRO_HIGH, aupro_lower)],
    )


@pytest.mark.parametrize(
    ("i_auroc_steps", "aupro_step", "passed"),
    [
        ((-1, 1, 0), 1, True),  # one aggregation above the I-AUROC bound is enough
        ((-1, 0, 0), 1, False),  # equal to the bound is not above it
        ((1, 1, 1), 0, False),  # AU-PRO@0.30 equal to its bound fails
        ((1, 1, 1), -1, False),
    ],
)
def test_gate_rule(i_auroc_steps, aupro_step, passed):
    eps = 0.01  # test-only offset from the bounds
    tables = [
        _table(agg, sc.GATE_I_AUROC_LOWER + step * eps, sc.GATE_AUPRO30_LOWER + aupro_step * eps)
        for agg, step in zip(CONFIG.aggregations, i_auroc_steps, strict=True)
    ]
    assert sc.gate(tables).passed is passed


def test_gate_refuses_pixel_rows_that_differ_between_aggregations():
    a = _table(CONFIG.aggregations[0], 0.9, 0.5)
    b = _table(CONFIG.aggregations[1], 0.9, 0.6)
    with pytest.raises(ContractError, match="must not depend on the aggregation"):
        sc.gate([a, b])


def test_parallel_jobs_give_the_serial_results(world: dict):
    cell = inputs(world, list(CONFIG.aggregations))
    serial = sc.cell_tables(cell, CONFIG, n_replicates=N_REPLICATES, workers=1)
    parallel = sc.cell_tables(cell, CONFIG, n_replicates=N_REPLICATES, workers=2)
    assert serial == parallel


def test_all_aggregations_in_one_run_equal_one_run_each(world: dict):
    together, apart = world["tmp"] / "together", world["tmp"] / "apart"
    run_score(world, list(CONFIG.aggregations), together)
    for agg in CONFIG.aggregations:
        run_score(world, agg, apart)
    for agg in CONFIG.aggregations:
        pairs = zip(
            metric_table_paths(together, RUN_ID, agg),
            metric_table_paths(apart, RUN_ID, agg),
            strict=True,
        )
        for a, b in pairs:
            assert a.read_bytes() == b.read_bytes()


def test_point_estimates_print_first_then_co_primary_cis(world: dict):
    lines: list[str] = []
    cell = inputs(world, list(CONFIG.aggregations))
    sc.cell_tables(cell, CONFIG, n_replicates=N_REPLICATES, log=lines.append)
    first_ci = next(i for i, line in enumerate(lines) if line.startswith("["))
    head = lines[:first_ci]
    assert head[0].startswith("point estimates") and head[-1].startswith("ETA: serial")
    jobs = sc.plan_jobs(CONFIG, sc._scopes(cell), cell.aggregations)
    for job in jobs:
        if job.kind != sc.KIND_RECALL:
            assert any(line.startswith(f"  {job.label} = ") for line in head)
    done = lines[first_ci:]
    assert len(done) == len(jobs)
    kinds = [
        next(j.kind for j in jobs if line.split("] ", 1)[1].startswith(j.label)) for line in done
    ]
    n_primary = sum(k in sc.PRIMARY_KINDS for k in kinds)
    assert all(k in sc.PRIMARY_KINDS for k in kinds[:n_primary])  # serial: co-primary first


def test_eta_only_writes_nothing(world: dict):
    lines: list[str] = []
    out = world["tmp"] / "eta"
    assert run_score(world, list(CONFIG.aggregations), out, eta_only=True, log=lines.append) == []
    assert not out.exists() and lines[-1].startswith("ETA: serial")


def test_eta_is_one_evaluation_per_replicate_plus_the_estimate():
    jobs = [sc.Job("pooled", sc.KIND_P_AP), sc.Job("pooled", sc.KIND_RECALL)]
    seconds = {jobs[0]: 2.0, jobs[1]: 1.0}
    # 9 replicates + 1 estimate = 10 evaluations per job: 20 s and 10 s
    assert sc.eta_seconds(seconds, 9, 1) == (30.0, 30.0)
    assert sc.eta_seconds(seconds, 9, 2) == (30.0, 20.0)  # the longest job bounds it
    assert sc.eta_seconds(seconds, 9, 4) == (30.0, 20.0)
