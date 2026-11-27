"""Tests for the data contracts (task #47). CPU only: synthetic data in a temp directory.

No dataset, no Modal, no holdout image: ``split.json`` is a synthetic fixture (names only). Expected
values come from the module constants, ``project1.tracking`` (drift test only) or hand-computed
fixtures marked test-only.
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

import project1.ops.tracking as tracking
from project1.core.contracts import (
    INF_TOKEN,
    MAP_DTYPE,
    MAP_GRID,
    MAPS_FILE,
    MAPS_INDEX_FILE,
    PROVENANCE_FIELDS,
    SCHEMA_VERSION,
    SCORES_FILE,
    THRESHOLDS_FILE,
    ContractError,
    InferenceMetadata,
    MetricRow,
    MetricTable,
    Provenance,
    ProvenanceBase,
    ScoreRow,
    ScoresFile,
    ThresholdsHeader,
    TrainMetadata,
    assert_dev_only,
    checkpoint_relpath,
    dev_count,
    expected_map_bytes,
    metric_table,
    metric_table_paths,
    next_attempt,
    output_dir,
    paths,
    provenance,
    read_inference_metadata,
    read_maps,
    read_metric_table,
    read_metric_table_csv,
    read_scores,
    read_thresholds_header,
    read_train_metadata,
    scores,
    write_inference_metadata,
    write_maps,
    write_metric_table,
    write_scores,
    write_thresholds_header,
    write_train_metadata,
)
from project1.core.split import CLASSES, FORMAT_VERSION

# ---- test-only fixtures (hand-built) ----
CONFIG_HASH = "a" * 64  # test-only
SPLIT_HASH = "b" * 64  # test-only
OTHER_HASH = "c" * 64  # test-only
SHA40 = "d" * 40  # test-only
RUN_ID = "baseline392-20260101T000000Z-l4-small"  # test-only
AGGS = ["agg_a", "agg_b", "agg_c"]  # test-only names; real ones come from the config

# (id, class, split label string, set); ids are sorted ascending already
SPLIT_IMAGES = [
    ("Casting_class1/test/defective/d1.jpg", CLASSES[0], "defective", "dev"),
    ("Casting_class1/test/good/g1.jpg", CLASSES[0], "good", "dev"),
    ("Casting_class2/test/defective/d2.jpg", CLASSES[1], "defective", "dev"),
    ("Casting_class2/test/defective/h2.jpg", CLASSES[1], "defective", "holdout"),
    ("Casting_class3/test/good/g3.jpg", CLASSES[2], "good", "dev"),
]
DEV_IDS = [i for i, _, _, s in SPLIT_IMAGES if s == "dev"]


def make_split() -> dict:
    images: dict = {c: [] for c in CLASSES}
    for image_id, cls, label, subset in SPLIT_IMAGES:
        images[cls].append({"id": image_id, "label": label, "set": subset})
    return {"format_version": FORMAT_VERSION, "sha256": SPLIT_HASH, "images": images}


def prov() -> dict:
    return {
        "run_id": RUN_ID,
        "resolution": 392,
        "config_hash": CONFIG_HASH,
        "split_hash": SPLIT_HASH,
    }


def make_scores(ids=None) -> ScoresFile:
    ids = DEV_IDS if ids is None else ids
    meta = {i: (c, 1 if lab == "defective" else 0) for i, c, lab, _ in SPLIT_IMAGES}
    rows = [
        ScoreRow(
            image_id=i,
            **{"class": meta[i][0]},
            label=meta[i][1],
            scores={a: 0.1 * (k + 1) + n / 3 for k, a in enumerate(AGGS)},
        )
        for n, i in enumerate(ids)
    ]
    return ScoresFile(**prov(), aggregations=AGGS, rows=rows)


def make_maps(n: int = 4) -> np.ndarray:  # 4 = len(DEV_IDS)
    rng = np.random.default_rng(0)  # test-only fixture
    return rng.random((n, MAP_GRID, MAP_GRID), dtype=np.float32)


def train_meta() -> TrainMetadata:
    return TrainMetadata(
        **prov(),
        submodule_commit=SHA40,
        git_commit=SHA40,
        git_dirty=False,
        seed=9,
        backbone="dinov2reg_vit_small_14",
        steps=10000,
        gpu_type="L4",
        price_usd_per_second=0.0002,
        cuda_alloc_conf="expandable_segments:True",
        wall_seconds=1234.5,
        gpu_hours=0.343,
        cost_usd=0.25,
        checkpoint=checkpoint_relpath(RUN_ID),
    )


def inference_meta() -> InferenceMetadata:
    return InferenceMetadata(
        **prov(),
        attempt=1,
        git_commit=SHA40,
        git_dirty=True,
        gpu_type="L4",
        price_usd_per_second=0.0002,
        cuda_alloc_conf="",
        n_images=len(DEV_IDS),
        latency_median_seconds=0.05,
        peak_vram_gib=3.2,
        wall_seconds=60.0,
        gpu_hours=0.017,
        cost_usd=0.01,
    )


def thresholds(t_review=1.5, t_ng=2.5, **extra) -> ThresholdsHeader:
    return ThresholdsHeader(**prov(), aggregation=AGGS[0], t_review=t_review, t_ng=t_ng, **extra)


def mutate_json(path: Path, **changes) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is KeyError:
            del data[key]
        else:
            data[key] = value
    path.write_text(json.dumps(data), encoding="utf-8")


def read_s(path: Path, split=None, **kw):
    return read_scores(path, split=split or make_split(), config_hash=CONFIG_HASH, **kw)


@pytest.fixture
def scores_path(tmp_path: Path) -> Path:
    path = tmp_path / SCORES_FILE
    write_scores(path, make_scores(), split=make_split())
    return path


# ---- round trips and byte stability ----
def test_scores_round_trip_and_arrays(scores_path: Path):
    loaded = read_s(scores_path)
    assert loaded == make_scores()
    for agg in AGGS:
        arr = loaded.scores_array(agg)
        assert arr.dtype == np.float64 and arr.ndim == 1 and arr.shape == (len(DEV_IDS),)
    labels = loaded.labels_array()
    assert labels.ndim == 1 and labels.dtype == np.int64
    assert labels.tolist() == [1, 0, 1, 0]  # test-only, from SPLIT_IMAGES


def test_scores_are_sorted_on_write(tmp_path: Path):
    shuffled = make_scores(list(reversed(DEV_IDS)))
    path = tmp_path / SCORES_FILE
    write_scores(path, shuffled, split=make_split())
    assert read_s(path).image_ids() == sorted(DEV_IDS)


def test_float64_round_trips_exactly(tmp_path: Path):
    f = make_scores()
    f.rows[0].scores[AGGS[0]] = 0.1 + 0.2  # 0.30000000000000004
    path = tmp_path / SCORES_FILE
    write_scores(path, f, split=make_split())
    assert read_s(path).rows[0].scores[AGGS[0]] == 0.1 + 0.2


def test_maps_round_trip_keeps_dtype_and_shape(tmp_path: Path):
    maps = make_maps()
    write_maps(tmp_path, ProvenanceBase(**prov()), DEV_IDS, maps, split=make_split())
    data = read_maps(tmp_path, split=make_split(), config_hash=CONFIG_HASH)
    assert data.maps.dtype == MAP_DTYPE and data.maps.shape == (len(DEV_IDS), MAP_GRID, MAP_GRID)
    assert np.array_equal(data.maps, maps)
    assert data.index.image_ids == DEV_IDS
    size = (tmp_path / MAPS_FILE).stat().st_size
    assert expected_map_bytes(dev_count(make_split())) <= size < expected_map_bytes(4) + 1024


def test_expected_map_bytes_is_the_same_at_every_resolution():
    assert expected_map_bytes(10) == 10 * MAP_GRID * MAP_GRID * MAP_DTYPE.itemsize
    assert dev_count(make_split()) == len(DEV_IDS)


def test_metadata_round_trips(tmp_path: Path):
    write_train_metadata(tmp_path / "run_metadata.json", train_meta())
    write_inference_metadata(tmp_path / "inference_metadata.json", inference_meta())
    t = read_train_metadata(
        tmp_path / "run_metadata.json", config_hash=CONFIG_HASH, split_hash=SPLIT_HASH
    )
    i = read_inference_metadata(
        tmp_path / "inference_metadata.json", config_hash=CONFIG_HASH, split_hash=SPLIT_HASH
    )
    assert t == train_meta() and i == inference_meta()
    assert t.seed == 9 and t.checkpoint == f"checkpoints/{RUN_ID}/model.pt"


def test_thresholds_header_round_trip_and_extra_fields(tmp_path: Path):
    header = thresholds(achieved={"miss_rate": 0.0})
    write_thresholds_header(tmp_path / THRESHOLDS_FILE, header)
    back = read_thresholds_header(
        tmp_path / THRESHOLDS_FILE, config_hash=CONFIG_HASH, split_hash=SPLIT_HASH
    )
    assert back == header and back.model_extra == {"achieved": {"miss_rate": 0.0}}


def test_same_content_gives_byte_identical_files(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        write_scores(d / SCORES_FILE, make_scores(list(reversed(DEV_IDS))), split=make_split())
        write_maps(d, ProvenanceBase(**prov()), DEV_IDS, make_maps(), split=make_split())
        write_train_metadata(d / "run_metadata.json", train_meta())
        write_inference_metadata(d / "inference_metadata.json", inference_meta())
        write_thresholds_header(d / THRESHOLDS_FILE, thresholds(t_ng=math.inf))
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir()) and len(names) == 6
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes()
    for name in names:
        raw = (a / name).read_bytes()
        assert str(tmp_path).encode() not in raw
        if name.endswith(".json"):
            assert b"\r" not in raw
    text = (a / SCORES_FILE).read_text(encoding="utf-8")
    keys = list(json.loads(text))
    assert keys == sorted(keys)


def test_writer_never_overwrites(tmp_path: Path, scores_path: Path):
    with pytest.raises(ContractError, match="already exists"):
        write_scores(scores_path, make_scores(), split=make_split())
    write_maps(tmp_path, ProvenanceBase(**prov()), DEV_IDS, make_maps(), split=make_split())
    with pytest.raises(ContractError, match=MAPS_FILE):
        write_maps(tmp_path, ProvenanceBase(**prov()), DEV_IDS, make_maps(), split=make_split())


# ---- one test per failure case (the message names the file and the field) ----
def test_missing_file(tmp_path: Path):
    path = tmp_path / SCORES_FILE
    with pytest.raises(ContractError, match=rf"{SCORES_FILE}: file is missing"):
        read_s(path)
    with pytest.raises(ContractError, match=MAPS_INDEX_FILE):
        read_maps(tmp_path, split=make_split(), config_hash=CONFIG_HASH)


def test_missing_npy_file(tmp_path: Path):
    write_maps(tmp_path, ProvenanceBase(**prov()), DEV_IDS, make_maps(), split=make_split())
    (tmp_path / MAPS_FILE).unlink()
    with pytest.raises(ContractError, match=rf"{MAPS_FILE}: file is missing"):
        read_maps(tmp_path, split=make_split(), config_hash=CONFIG_HASH)


def test_missing_field(scores_path: Path):
    mutate_json(scores_path, run_id=KeyError)
    with pytest.raises(ContractError) as err:
        read_s(scores_path)
    assert SCORES_FILE in str(err.value) and "'run_id'" in str(err.value)
    assert "missing" in str(err.value)


def test_unknown_schema_version_names_both_versions(scores_path: Path):
    mutate_json(scores_path, schema_version=SCHEMA_VERSION + 1)
    with pytest.raises(ContractError) as err:
        read_s(scores_path)
    msg = str(err.value)
    assert SCORES_FILE in msg and "schema_version" in msg
    assert str(SCHEMA_VERSION + 1) in msg and f"version {SCHEMA_VERSION}" in msg


def test_missing_schema_version(scores_path: Path):
    mutate_json(scores_path, schema_version=KeyError)
    with pytest.raises(ContractError, match="'schema_version': is missing"):
        read_s(scores_path)


def test_wrong_dtype_of_a_field(scores_path: Path):
    mutate_json(scores_path, resolution="392")
    with pytest.raises(ContractError) as err:
        read_s(scores_path)
    assert SCORES_FILE in str(err.value) and "'resolution'" in str(err.value)


def test_wrong_map_dtype_on_write_and_read(tmp_path: Path):
    with pytest.raises(ContractError, match="'dtype'"):
        write_maps(
            tmp_path / "w",
            ProvenanceBase(**prov()),
            DEV_IDS,
            make_maps().astype(np.float64),
            split=make_split(),
        )
    d = tmp_path / "r"
    write_maps(d, ProvenanceBase(**prov()), DEV_IDS, make_maps(), split=make_split())
    np.save(d / MAPS_FILE, make_maps().astype(np.float64))
    with pytest.raises(ContractError) as err:
        read_maps(d, split=make_split(), config_hash=CONFIG_HASH)
    assert MAPS_FILE in str(err.value) and "'dtype'" in str(err.value)


def test_wrong_map_shape_on_write_and_read(tmp_path: Path):
    with pytest.raises(ContractError, match="'shape'"):
        write_maps(
            tmp_path / "w",
            ProvenanceBase(**prov()),
            DEV_IDS,
            np.zeros((len(DEV_IDS), 64, 64), dtype=np.float32),
            split=make_split(),
        )
    d = tmp_path / "r"
    write_maps(d, ProvenanceBase(**prov()), DEV_IDS, make_maps(), split=make_split())
    np.save(d / MAPS_FILE, make_maps(len(DEV_IDS) - 1))
    with pytest.raises(ContractError) as err:
        read_maps(d, split=make_split(), config_hash=CONFIG_HASH)
    assert MAPS_FILE in str(err.value) and "'shape'" in str(err.value)


def test_nan_in_scores(scores_path: Path):
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    data["rows"][1]["scores"][AGGS[1]] = float("nan")
    scores_path.write_text(json.dumps(data), encoding="utf-8")  # writes the NaN literal
    with pytest.raises(ContractError) as err:
        read_s(scores_path)
    assert SCORES_FILE in str(err.value) and DEV_IDS[1] in str(err.value)
    assert "rows.1" in str(err.value)


def test_inf_in_scores_is_refused_on_write():
    with pytest.raises(ValueError, match="not allowed"):
        ScoreRow(image_id=DEV_IDS[0], **{"class": CLASSES[0]}, label=1, scores={AGGS[0]: math.inf})


def test_missing_aggregation_key_in_a_row(scores_path: Path):
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    del data["rows"][2]["scores"][AGGS[2]]
    scores_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError) as err:
        read_s(scores_path)
    assert "rows[2].scores" in str(err.value) and DEV_IDS[2] in str(err.value)


def test_nan_in_maps(tmp_path: Path):
    maps = make_maps()
    maps[1, 3, 3] = np.nan
    with pytest.raises(ContractError) as err:
        write_maps(tmp_path, ProvenanceBase(**prov()), DEV_IDS, maps, split=make_split())
    assert (
        MAPS_FILE in str(err.value) and "'values'" in str(err.value) and "row 1" in str(err.value)
    )
    d = tmp_path / "r"
    write_maps(d, ProvenanceBase(**prov()), DEV_IDS, make_maps(), split=make_split())
    np.save(d / MAPS_FILE, maps)
    with pytest.raises(ContractError, match="'values'"):
        read_maps(d, split=make_split(), config_hash=CONFIG_HASH)


def test_duplicate_image_ids_in_scores_and_maps(scores_path: Path, tmp_path: Path):
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    data["rows"][1]["image_id"] = data["rows"][0]["image_id"]
    scores_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError) as err:
        read_s(scores_path)
    assert SCORES_FILE in str(err.value) and "duplicate" in str(err.value)
    assert "rows[1].image_id" in str(err.value)
    d = tmp_path / "m"
    write_maps(d, ProvenanceBase(**prov()), DEV_IDS, make_maps(), split=make_split())
    idx = json.loads((d / MAPS_INDEX_FILE).read_text(encoding="utf-8"))
    idx["image_ids"][1] = idx["image_ids"][0]
    (d / MAPS_INDEX_FILE).write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ContractError) as err:
        read_maps(d, split=make_split(), config_hash=CONFIG_HASH)
    assert MAPS_INDEX_FILE in str(err.value) and "'image_ids'" in str(err.value)


@pytest.mark.parametrize("bad", [2, -1, True, 0.5])
def test_label_outside_zero_one(scores_path: Path, bad):
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    data["rows"][0]["label"] = bad
    scores_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError) as err:
        read_s(scores_path)
    assert SCORES_FILE in str(err.value) and "rows.0.label" in str(err.value)


def test_label_must_agree_with_split(scores_path: Path):
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    data["rows"][0]["label"] = 0  # d1.jpg is defective in the split
    scores_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError, match=r"rows\[0\]\.label"):
        read_s(scores_path)


def test_config_hash_and_split_hash_mismatch_say_which(scores_path: Path):
    with pytest.raises(ContractError) as err:
        read_scores(scores_path, split=make_split(), config_hash=OTHER_HASH)
    assert "'config_hash'" in str(err.value) and SCORES_FILE in str(err.value)
    with pytest.raises(ContractError) as err:
        read_scores(scores_path, split=make_split(), config_hash=CONFIG_HASH, split_hash=OTHER_HASH)
    assert "'split_hash'" in str(err.value) and "'config_hash'" not in str(err.value)
    split = make_split() | {"sha256": OTHER_HASH}  # default split_hash = the split's sha256
    with pytest.raises(ContractError, match="'split_hash'"):
        read_s(scores_path, split=split)


def test_hash_mismatch_in_metadata_and_thresholds(tmp_path: Path):
    write_train_metadata(tmp_path / "m.json", train_meta())
    with pytest.raises(ContractError, match="'config_hash'"):
        read_train_metadata(tmp_path / "m.json", config_hash=OTHER_HASH, split_hash=SPLIT_HASH)
    write_thresholds_header(tmp_path / THRESHOLDS_FILE, thresholds())
    with pytest.raises(ContractError, match="'split_hash'"):
        read_thresholds_header(
            tmp_path / THRESHOLDS_FILE, config_hash=CONFIG_HASH, split_hash=OTHER_HASH
        )


def test_bad_hash_format_and_run_id_are_refused():
    with pytest.raises(ValueError, match="sha256"):
        ProvenanceBase(**{**prov(), "config_hash": "xyz"})
    with pytest.raises(ValueError, match="run_id|does not match"):
        ProvenanceBase(**{**prov(), "run_id": "../evil"})


def test_aggregation_field_only_where_it_applies():
    with pytest.raises(ValueError, match="aggregation"):
        ProvenanceBase(**prov(), aggregation=AGGS[0])
    with pytest.raises(ValueError, match="omit the field"):
        Provenance(**prov(), aggregation=provenance.NO_AGGREGATION)


# ---- the holdout refusal ----
def test_score_reader_refuses_a_holdout_id(tmp_path: Path):
    holdout = "Casting_class2/test/defective/h2.jpg"
    meta = {i: (c, 1 if lab == "defective" else 0) for i, c, lab, _ in SPLIT_IMAGES}
    rows = [
        ScoreRow(
            image_id=i,
            **{"class": meta[i][0]},
            label=meta[i][1],
            scores={a: 0.5 for a in AGGS},
        )
        for i in [*DEV_IDS, holdout]
    ]
    bad = ScoresFile(**prov(), aggregations=AGGS, rows=rows)
    path = tmp_path / SCORES_FILE
    with pytest.raises(ContractError) as err:  # the writer refuses it too
        write_scores(path, bad, split=make_split())
    assert holdout in str(err.value) and "holdout" in str(err.value)
    # a file that already holds the id: write the JSON by hand, bypassing the writer
    data = bad.model_dump(by_alias=True)
    data["rows"] = sorted(data["rows"], key=lambda r: r["image_id"])
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError) as err:
        read_s(path)
    assert holdout in str(err.value) and SCORES_FILE in str(err.value)


def test_maps_refuse_holdout_ids(tmp_path: Path):
    ids = sorted([*DEV_IDS, "Casting_class2/test/defective/h2.jpg"])
    with pytest.raises(ContractError, match="h2.jpg"):
        write_maps(tmp_path, ProvenanceBase(**prov()), ids, make_maps(len(ids)), split=make_split())
    assert not (tmp_path / MAPS_FILE).exists()


def test_assert_dev_only_names_the_first_offender_and_unknown_ids():
    split = make_split()
    assert_dev_only(DEV_IDS, split)
    with pytest.raises(ContractError, match="h2.jpg") as err:
        assert_dev_only([DEV_IDS[0], "Casting_class2/test/defective/h2.jpg", "zzz.jpg"], split)
    assert "zzz.jpg" not in str(err.value) and "image_ids[1]" in str(err.value)
    with pytest.raises(ContractError, match="not in split.json"):
        assert_dev_only(["Casting_class9/x.jpg"], split)


def test_assert_dev_only_reads_a_path_and_checks_format_version(tmp_path: Path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps(make_split()), encoding="utf-8")
    assert_dev_only(DEV_IDS, path)
    bad = make_split() | {"format_version": FORMAT_VERSION + 1}
    with pytest.raises(ContractError, match="format_version"):
        assert_dev_only(DEV_IDS, bad)


# ---- +infinity ----
def test_infinity_encoding_with_an_empty_review_band(tmp_path: Path):
    header = thresholds(t_review=math.inf, t_ng=math.inf)  # no image in REVIEW or NG
    path = tmp_path / THRESHOLDS_FILE
    write_thresholds_header(path, header)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["t_review"] == INF_TOKEN and raw["t_ng"] == INF_TOKEN
    assert "Infinity" not in path.read_text(encoding="utf-8")
    back = read_thresholds_header(path, config_hash=CONFIG_HASH, split_hash=SPLIT_HASH)
    assert back.t_review == math.inf and back.t_ng == math.inf and back == header
    equal = thresholds(t_review=2.0, t_ng=2.0)  # empty REVIEW band, finite values
    write_thresholds_header(tmp_path / "eq.json", equal)
    assert (
        read_thresholds_header(tmp_path / "eq.json", config_hash=CONFIG_HASH, split_hash=SPLIT_HASH)
        == equal
    )


@pytest.mark.parametrize("bad", [None, "-inf", "inf", "NaN", float("nan"), -math.inf, True])
def test_bad_threshold_values_are_errors(tmp_path: Path, bad):
    path = tmp_path / THRESHOLDS_FILE
    write_thresholds_header(path, thresholds())
    mutate_json(path, t_ng=bad)
    with pytest.raises(ContractError) as err:
        read_thresholds_header(path, config_hash=CONFIG_HASH, split_hash=SPLIT_HASH)
    assert THRESHOLDS_FILE in str(err.value) and "'t_ng'" in str(err.value)


def test_threshold_order_and_extra_field_must_be_finite(tmp_path: Path):
    with pytest.raises(ValueError, match="t_review"):
        thresholds(t_review=3.0, t_ng=2.0)
    with pytest.raises(ContractError, match="cannot serialize"):
        write_thresholds_header(tmp_path / THRESHOLDS_FILE, thresholds(rate=math.inf))


# ---- a score file feeds the metric functions without conversion ----
def test_three_aggregations_load_as_metric_ready_arrays(tmp_path: Path):
    path = tmp_path / SCORES_FILE
    write_scores(path, make_scores(), split=make_split())
    loaded = read_s(path)
    assert loaded.aggregations == AGGS
    labels = loaded.labels_array()
    for agg in AGGS:
        s = loaded.scores_array(agg)
        assert s.dtype == scores.SCORE_DTYPE == np.float64
        assert s.ndim == 1 and labels.ndim == 1 and s.shape == labels.shape
        assert np.isfinite(s).all()
    assert set(labels.tolist()) <= {0, 1}
    # results never depend on image order: the arrays are the same whichever order was written
    path2 = tmp_path / "shuffled" / SCORES_FILE
    write_scores(path2, make_scores(list(reversed(DEV_IDS))), split=make_split())
    assert read_s(path2).image_ids() == loaded.image_ids()  # the file order is canonical


# ---- paths and the provenance constants ----
def test_paths_and_attempts(tmp_path: Path):
    assert checkpoint_relpath(RUN_ID) == f"checkpoints/{RUN_ID}/model.pt"
    assert output_dir(RUN_ID, 2, tmp_path) == tmp_path / "outputs" / RUN_ID / "attempt-2"
    assert next_attempt(RUN_ID, tmp_path) == paths.FIRST_ATTEMPT
    (tmp_path / "outputs" / RUN_ID / "attempt-1").mkdir(parents=True)
    (tmp_path / "outputs" / RUN_ID / "attempt-3").mkdir()
    (tmp_path / "outputs" / RUN_ID / "notes").mkdir()
    assert next_attempt(RUN_ID, tmp_path) == 4
    with pytest.raises(ContractError):
        output_dir(RUN_ID, 0, tmp_path)
    with pytest.raises(ContractError):
        output_dir("../x", 1, tmp_path)


def test_checkpoint_path_must_be_relative():
    with pytest.raises(ValueError, match="relative"):
        TrainMetadata(**{**train_meta().model_dump(), "checkpoint": "/abs/model.pt"})


def test_metadata_field_lists_match_the_parameters_table():
    assert set(PROVENANCE_FIELDS) - {"aggregation"} <= set(TrainMetadata.model_fields)
    assert "aggregation" not in TrainMetadata.model_fields
    assert "aggregation" not in InferenceMetadata.model_fields
    assert {"seed", "checkpoint", "submodule_commit", "backbone", "steps"} <= set(
        TrainMetadata.model_fields
    )
    assert {"attempt", "n_images", "latency_median_seconds", "peak_vram_gib"} <= set(
        InferenceMetadata.model_fields
    )
    assert "seed" not in InferenceMetadata.model_fields  # joined by run_id, not copied


def test_constants_have_not_drifted_from_tracking():
    assert provenance.RUN_KINDS == tracking.RUN_KINDS
    assert provenance.NO_AGGREGATION == tracking.NO_AGGREGATION
    assert provenance.RUN_ID_PATTERN.pattern == tracking.RUN_ID_PATTERN.pattern
    assert provenance.SCHEMA_VERSION == tracking.SCHEMA_VERSION  # both start at 1, but are separate
    assert paths.FIRST_ATTEMPT == tracking.FIRST_ATTEMPT
    assert provenance.PROVENANCE_FIELDS[1] == tracking.TAG_RUN_ID
    assert "aggregation" == tracking.TAG_AGGREGATION in provenance.PROVENANCE_FIELDS
    assert tracking.TAG_SCHEMA in provenance.PROVENANCE_FIELDS
    for name in ("resolution", "config_hash", "split_hash"):
        assert name in tracking.REQUIRED_PARAMS and name in provenance.PROVENANCE_FIELDS


def test_contracts_package_does_not_import_mlflow_or_torch():
    import subprocess
    import sys

    code = (
        "import sys, project1.core.contracts; "
        "bad = [m for m in ('mlflow', 'torch', 'project1.ops.tracking') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-I", "-c", code]).returncode == 0


# ---- the worked examples of the document are valid against the module ----
DOC = Path(__file__).resolve().parents[2] / "_docs" / "data-contracts.md"


def doc_examples() -> dict[str, str]:
    """Example JSON blocks of the document, by file name (hashes expanded from ``aaaa...``)."""
    text = DOC.read_text(encoding="utf-8")
    found = re.findall(
        r"^Example `(\w+\.json)`[^\n]*\n(?:[^\n]*\n)*?\n```json\n(.*?)```", text, re.M | re.S
    )
    out: dict[str, str] = {}
    for name, body in found:
        body = body.replace("aaaa...", CONFIG_HASH).replace("bbbb...", SPLIT_HASH)
        out[name if name not in out else f"{name}#2"] = body
    return out


def test_document_examples_are_valid_against_the_readers(tmp_path: Path):
    examples = doc_examples()
    assert set(examples) == {
        "maps_index.json",
        "scores.json",
        "run_metadata.json",
        "inference_metadata.json",
        "thresholds.json",
        "thresholds.json#2",
        "agg_a.json",
    }
    kw = {"config_hash": CONFIG_HASH, "split_hash": SPLIT_HASH}
    for name, body in examples.items():
        (tmp_path / name.replace("#", "_")).write_text(body, encoding="utf-8")
    train = read_train_metadata(tmp_path / "run_metadata.json", **kw)
    assert train.seed == 9 and train.checkpoint == checkpoint_relpath(train.run_id)
    infer = read_inference_metadata(tmp_path / "inference_metadata.json", **kw)
    assert infer.run_id == train.run_id and infer.attempt == 1
    # every documented field is shown: nothing is truncated
    for name, fields in (
        ("run_metadata.json", provenance_fields_of(TrainMetadata)),
        ("inference_metadata.json", provenance_fields_of(InferenceMetadata)),
    ):
        assert set(json.loads(examples[name])) == set(fields)
    ng_empty = read_thresholds_header(tmp_path / "thresholds.json", **kw)
    assert ng_empty.t_review == 2.0 and ng_empty.t_ng == math.inf
    review_empty = read_thresholds_header(tmp_path / "thresholds.json_2", **kw)
    assert review_empty.t_review == math.inf and review_empty.t_ng == math.inf
    split = make_split()
    got = read_scores(tmp_path / "scores.json", split=split, config_hash=CONFIG_HASH)
    assert got.aggregations == AGGS
    index = json.loads(examples["maps_index.json"])
    assert index["dtype"] == str(np.dtype(MAP_DTYPE)) and index["shape"][1:] == [MAP_GRID] * 2
    assert_dev_only(index["image_ids"], split)
    table = read_metric_table(tmp_path / "agg_a.json", **kw)
    assert table.aggregation == "agg_a" and table.row("FNR@FPR@0.05").achieved_fpr is not None


def provenance_fields_of(model) -> list[str]:
    return list(model.model_fields)


# ---- metric table (task #22) ----
def make_metric_table(aggregation: str = AGGS[0]) -> MetricTable:
    """Test-only table: a full row, a row with empty fields, a per-class row."""
    rows = [
        MetricRow(
            metric="FNR@FPR@0.05",
            scope=metric_table.POOLED_SCOPE,
            estimate=0.1 + 0.2,  # not exactly representable: checks repr round-trip
            ci_lower=0.25,
            ci_upper=1.0,
            achieved_fpr=1 / 3,
            n_good=3,
            n_defective=4,
            note="image-level FPR target 0.05",
        ),
        MetricRow(
            metric="recall@pixel-FPR0.05/size4-inf",
            scope=CLASSES[0],
            n_good=1,
            n_defective=2,
            n_regions=0,
            note="no region in this group; a, b",
        ),
        MetricRow(
            metric="P-AP",
            scope=CLASSES[2],
            estimate=0.5,
            ci_lower=0.4,
            ci_upper=0.6,
            n_good=2,
            n_defective=2,
        ),
    ]
    return MetricTable(
        run_id=RUN_ID,
        resolution=392,
        aggregation=aggregation,
        config_hash=CONFIG_HASH,
        split_hash=SPLIT_HASH,
        rows=rows,
    )


def test_metric_table_round_trips_through_json_and_csv(tmp_path: Path):
    table = make_metric_table()
    json_path, csv_path = write_metric_table(tmp_path, table)
    assert (json_path, csv_path) == metric_table_paths(tmp_path, RUN_ID, AGGS[0])
    assert json_path == tmp_path / RUN_ID / f"{AGGS[0]}.json"
    kw = {"config_hash": CONFIG_HASH, "split_hash": SPLIT_HASH}
    assert read_metric_table(json_path, **kw) == table
    assert read_metric_table_csv(csv_path, **kw) == table
    header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert tuple(header) == metric_table.ROW_COLUMNS + PROVENANCE_FIELDS
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert {k for k in PROVENANCE_FIELDS} <= set(data) and data["aggregation"] == AGGS[0]
    assert "estimate" not in data["rows"][1]  # an empty field is absent


def test_metric_table_is_byte_identical_and_never_overwritten(tmp_path: Path):
    first = write_metric_table(tmp_path / "a", make_metric_table())
    second = write_metric_table(tmp_path / "b", make_metric_table())
    for p, q in zip(first, second, strict=True):
        assert p.read_bytes() == q.read_bytes() and bytes([13]) not in p.read_bytes()  # no CR
    with pytest.raises(ContractError, match="already exists"):
        write_metric_table(tmp_path / "a", make_metric_table())


def test_metric_table_refuses_bad_content(tmp_path: Path):
    table = make_metric_table()
    with pytest.raises(ValueError, match="duplicate"):
        MetricTable(**{**table.model_dump(), "rows": [table.rows[0], table.rows[0]]})
    with pytest.raises(ValueError, match="scope"):
        MetricRow(metric="P-AP", scope="Casting_class9", n_good=1, n_defective=1)
    with pytest.raises(ValueError, match="all"):
        MetricRow(metric="P-AP", scope=CLASSES[0], estimate=0.5, n_good=1, n_defective=1)
    with pytest.raises(ValueError, match="above"):
        MetricRow(
            metric="P-AP",
            scope=CLASSES[0],
            estimate=0.5,
            ci_lower=0.6,
            ci_upper=0.4,
            n_good=1,
            n_defective=1,
        )
    with pytest.raises(ValueError, match="aggregation"):
        MetricTable(**{**table.model_dump(), "aggregation": provenance.NO_AGGREGATION})
    json_path, csv_path = write_metric_table(tmp_path, table)
    with pytest.raises(ContractError, match="config_hash"):
        read_metric_table(json_path, config_hash=OTHER_HASH, split_hash=SPLIT_HASH)
    with pytest.raises(ContractError, match="split_hash"):
        read_metric_table_csv(csv_path, config_hash=CONFIG_HASH, split_hash=OTHER_HASH)


def test_metric_table_pooled_scope_has_not_drifted_from_tracking():
    assert metric_table.POOLED_SCOPE == tracking.POOLED_SCOPE
