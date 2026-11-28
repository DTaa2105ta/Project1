"""Tests for the dev inference (task #21): ``project1.inference`` and ``modal_jobs/infer_dev.py``.

CPU only, synthetic data: ``split.json`` is a hand-built fixture (names only), maps are hand-built
or drawn from a seeded generator. No dataset, no Modal call, no holdout image. Expected values are
hand-computed from the rule in the ``project1.inference`` docstring (test-only fixtures).
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from project1.core.aggregation import aggregate, top_k_count
from project1.core.config import load_config
from project1.core.contracts import (
    MAP_GRID,
    MAPS_FILE,
    MAPS_INDEX_FILE,
    SCORES_FILE,
    ContractError,
    InferenceMetadata,
    ProvenanceBase,
    TrainMetadata,
    read_maps,
    read_scores,
)
from project1.core.contracts.paths import INFERENCE_METADATA_FILE
from project1.core.metrics.aupro import au_pro
from project1.core.split import CLASSES, FORMAT_VERSION
from project1.model import dinomaly2_adapter as adapter
from project1.ops import cost
from project1.pipeline.inference import (
    RUN_TOLERANCE,
    InferenceError,
    check_finite,
    check_rules,
    compare_attempts,
    image_scores,
    read_back,
    scores_for,
    write_attempt,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(ROOT / "configs" / "round0.yaml")
AGGS = list(CONFIG.aggregations)
ATTEMPT_FILES = (MAPS_FILE, MAPS_INDEX_FILE, SCORES_FILE, INFERENCE_METADATA_FILE)

# ---- test-only fixtures (hand-built) ----
CONFIG_HASH = "a" * 64
SPLIT_HASH = "b" * 64
SHA40 = "d" * 40
RUN_ID = "baseline392-20260101T000000Z-l4-small"
SPLIT_IMAGES = [  # (id, class, label string, set), ids sorted ascending
    ("Casting_class1/test/defective/d1.jpg", CLASSES[0], "defective", "dev"),
    ("Casting_class1/test/good/g1.jpg", CLASSES[0], "good", "dev"),
    ("Casting_class2/test/defective/h2.jpg", CLASSES[1], "defective", "holdout"),
    ("Casting_class3/test/good/g3.jpg", CLASSES[2], "good", "dev"),
]
DEV_IDS = [i for i, _, _, s in SPLIT_IMAGES if s == "dev"]
HOLDOUT_ID = SPLIT_IMAGES[2][0]


def make_split() -> dict:
    images: dict = {c: [] for c in CLASSES}
    for image_id, cls, label, subset in SPLIT_IMAGES:
        images[cls].append({"id": image_id, "label": label, "set": subset})
    return {"format_version": FORMAT_VERSION, "sha256": SPLIT_HASH, "images": images}


def provenance() -> ProvenanceBase:
    return ProvenanceBase(
        run_id=RUN_ID, resolution=392, config_hash=CONFIG_HASH, split_hash=SPLIT_HASH
    )


def metadata(n: int = len(DEV_IDS)) -> InferenceMetadata:
    return InferenceMetadata(
        **provenance().model_dump(),
        attempt=1,
        git_commit=SHA40,
        git_dirty=False,
        gpu_type="L4",
        price_usd_per_second=0.001,
        cuda_alloc_conf="expandable_segments:True",
        n_images=n,
        latency_median_seconds=0.02,
        peak_vram_gib=0.5,
        wall_seconds=10.0,
        gpu_hours=10.0 / 3600,
        cost_usd=0.01,
    )


def random_maps(n: int = len(DEV_IDS), seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((n, MAP_GRID, MAP_GRID), dtype=np.float32)


def planted_map() -> np.ndarray:
    """Test-only: 1 pixel = 10, 64 pixels = 2, 590 pixels = 1, the rest 0 (65536 pixels)."""
    flat = np.zeros(MAP_GRID * MAP_GRID, dtype=np.float32)
    flat[0] = 10.0
    flat[1:65] = 2.0
    flat[65:655] = 1.0
    return np.random.default_rng(1).permutation(flat).reshape(MAP_GRID, MAP_GRID)


def write(directory: Path, maps: np.ndarray, aggregations=None, scores=None, ids=None) -> None:
    aggregations = AGGS if aggregations is None else aggregations
    write_attempt(
        directory,
        provenance=provenance(),
        image_ids=DEV_IDS if ids is None else ids,
        maps=maps,
        scores=scores_for(maps, aggregations) if scores is None else scores,
        aggregations=aggregations,
        metadata=metadata(len(maps)),
        split=make_split(),
    )


def no_files(directory: Path) -> bool:
    return not any((directory / name).exists() for name in ATTEMPT_FILES)


# ---- the aggregation rule ----------------------------------------------------------------------


def test_rules_match_the_config_and_the_table():
    check_rules(CONFIG.aggregations)
    assert list(adapter.AGGREGATION_RULES) == AGGS
    # k = floor(65536 * fraction): 655.36 -> 655, 65.536 -> 65; max -> 1 (hand-computed)
    n = MAP_GRID * MAP_GRID
    assert [top_k_count(n, f) for f in adapter.AGGREGATION_RULES.values()] == [655, 65, 1]


def test_check_rules_stops_on_a_different_order_or_name():
    with pytest.raises(InferenceError, match="differ from the config"):
        check_rules(list(reversed(AGGS)))
    with pytest.raises(InferenceError):
        check_rules(AGGS[:2])


def test_top_k_count_floor_and_bounds():
    assert top_k_count(100, 0.019) == 1  # floor(1.9)
    assert top_k_count(100, None) == 1
    with pytest.raises(ValueError):
        top_k_count(50, 0.01)  # floor(0.5) = 0
    with pytest.raises(ValueError):
        top_k_count(10, 2.0)


def test_each_aggregation_on_a_hand_built_map():
    scores = image_scores(planted_map(), AGGS)
    top1, top01, mx = (scores[a] for a in AGGS)
    assert top1 == pytest.approx((10 + 64 * 2 + 590 * 1) / 655, abs=1e-12)  # 728/655
    assert top01 == pytest.approx((10 + 64 * 2) / 65, abs=1e-12)  # 138/65
    assert mx == 10.0
    assert len({top1, top01, mx}) == 3  # the three methods differ on this map


def test_aggregate_ties_do_not_matter():
    flat = np.array([3.0, 1.0, 3.0, 3.0], dtype=np.float32)
    assert aggregate(flat, 0.5) == 3.0  # k = 2, both from the tied 3.0s


# ---- AU-PRO does not depend on the aggregation (plan 7.6 [A]) -----------------------------------


def test_aupro_from_saved_maps_is_identical_for_every_aggregation(tmp_path):
    maps = random_maps()
    masks = np.zeros_like(maps, dtype=np.uint8)
    masks[0, 100:120, 30:60] = 1  # one defect region on the defective image (test-only)
    maps[0, 100:120, 30:60] += 0.5
    results, map_bytes, score_columns = {}, set(), {}
    for name in AGGS:
        directory = tmp_path / name
        write(directory, maps, aggregations=[name])
        saved = read_maps(directory, split=make_split(), config_hash=CONFIG_HASH)
        map_bytes.add((directory / MAPS_FILE).read_bytes())
        results[name] = (au_pro(saved.maps, masks, 0.05), au_pro(saved.maps, masks, 0.30))
        scores = read_scores(directory / SCORES_FILE, split=make_split(), config_hash=CONFIG_HASH)
        score_columns[name] = scores.scores_array(name).tolist()
    assert len(map_bytes) == 1  # the maps written do not depend on the requested aggregation
    assert len(set(results.values())) == 1, results  # identical AU-PRO, not just close
    assert len({tuple(v) for v in score_columns.values()}) == 3  # image scores differ


# ---- writing, read-back, NaN/inf, holdout ------------------------------------------------------


def test_write_and_read_back(tmp_path):
    maps = random_maps()
    write(tmp_path, maps)
    summary = read_back(
        tmp_path, split=make_split(), config_hash=CONFIG_HASH, split_hash=SPLIT_HASH
    )
    assert summary["maps_shape"] == [len(DEV_IDS), MAP_GRID, MAP_GRID]
    assert summary["maps_dtype"] == "float32"
    assert summary["aggregations"] == AGGS
    assert summary["score_rows"] == len(DEV_IDS)
    scores = read_scores(tmp_path / SCORES_FILE, split=make_split(), config_hash=CONFIG_HASH)
    assert scores.image_ids() == DEV_IDS
    assert scores.labels_array().tolist() == [1, 0, 0]
    expected = scores_for(maps, AGGS)
    for row, want in zip(scores.rows, expected, strict=True):
        assert row.scores == want  # float64 repr round-trips exactly


def test_two_writes_are_byte_identical(tmp_path):
    for name in ("a", "b"):
        write(tmp_path / name, random_maps())
    for file in ATTEMPT_FILES:
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()
    text = (tmp_path / "a" / SCORES_FILE).read_text(encoding="utf-8")
    assert str(tmp_path) not in text


def test_nan_map_fails_naming_the_image_and_writes_nothing(tmp_path):
    maps = random_maps()
    maps[1, 5, 5] = np.nan
    scores = [dict.fromkeys(AGGS, 0.5) for _ in DEV_IDS]  # finite scores: the map alone fails
    with pytest.raises(InferenceError) as err:
        write(tmp_path, maps, scores=scores)
    print(err.value)
    assert f"{DEV_IDS[1]} (map)" in str(err.value)
    assert no_files(tmp_path)


def test_inf_score_fails_naming_the_image_and_writes_nothing(tmp_path):
    maps = random_maps()
    scores = scores_for(maps, AGGS)
    scores[2][AGGS[0]] = math.inf
    with pytest.raises(InferenceError) as err:
        write(tmp_path, maps, scores=scores)
    print(err.value)
    assert f"{DEV_IDS[2]} (score {AGGS[0]} = inf)" in str(err.value)
    assert no_files(tmp_path)


def test_check_finite_count_mismatch():
    with pytest.raises(InferenceError, match="differ in count"):
        check_finite(DEV_IDS, random_maps(2), [{}, {}, {}])


def test_holdout_id_is_refused_and_nothing_written(tmp_path):
    ids = sorted([DEV_IDS[0], DEV_IDS[1], HOLDOUT_ID])
    with pytest.raises(ContractError, match="holdout"):
        write(tmp_path, random_maps(), ids=ids)
    assert no_files(tmp_path)


def test_an_attempt_is_never_overwritten(tmp_path):
    write(tmp_path, random_maps())
    with pytest.raises(ContractError, match="never overwritten"):
        write(tmp_path, random_maps(seed=3))


# ---- run-to-run comparison ---------------------------------------------------------------------


def _scores_file(directory: Path):
    return read_scores(directory / SCORES_FILE, split=make_split(), config_hash=CONFIG_HASH)


def test_compare_attempts_equal_and_beyond_tolerance(tmp_path):
    maps = random_maps()
    write(tmp_path / "1", maps)
    write(tmp_path / "2", maps)
    same = compare_attempts(_scores_file(tmp_path / "1"), _scores_file(tmp_path / "2"))
    assert same.max_abs_diff == 0.0 and same.within and same.tolerance == RUN_TOLERANCE
    scores = scores_for(maps, AGGS)
    scores[1][AGGS[2]] += 2 * RUN_TOLERANCE
    write(tmp_path / "3", maps, scores=scores)
    diff = compare_attempts(_scores_file(tmp_path / "1"), _scores_file(tmp_path / "3"))
    assert not diff.within
    assert (diff.image_id, diff.aggregation) == (DEV_IDS[1], AGGS[2])
    assert diff.max_abs_diff == pytest.approx(2 * RUN_TOLERANCE)
    assert "EXCEEDS" in diff.text("attempt-1", "attempt-3")


def test_compare_attempts_needs_the_same_ids(tmp_path):
    write(tmp_path / "1", random_maps())
    write(tmp_path / "2", random_maps(2), ids=DEV_IDS[:2])
    with pytest.raises(InferenceError):
        compare_attempts(_scores_file(tmp_path / "1"), _scores_file(tmp_path / "2"))


# ---- the job's pure parts ----------------------------------------------------------------------


def _load_job():
    spec = importlib.util.spec_from_file_location(
        "infer_dev_under_test", ROOT / "modal_jobs" / "infer.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


job = _load_job()


@pytest.fixture
def round_prices(monkeypatch):
    monkeypatch.setitem(cost.GPU_USD_PER_SECOND, "L4", 0.001)
    monkeypatch.setattr(cost, "CPU_USD_PER_CORE_SECOND", 0.0)
    monkeypatch.setattr(cost, "MEM_USD_PER_GIB_SECOND", 0.0)


def test_map_path_uses_the_post_processing_constants_of_the_table():
    post = adapter.MAP_POSTPROCESSING
    assert post["grid"] is MAP_GRID == 256  # imported from the contract, not retyped
    assert (post["resize_mode"], post["align_corners"]) == ("bilinear", False)
    assert (
        (post["gaussian_kernel"], post["gaussian_sigma"])
        == (
            adapter.GAUSSIAN_KERNEL,
            adapter.GAUSSIAN_SIGMA,
        )
        == (5, 4)
    )
    assert adapter.INFER_WARMUP_CALLS == 1
    meta = TrainMetadata.model_construct(backbone="b", checkpoint="checkpoints/x/model.pt")
    params = job.mlflow_params(meta)
    assert '"gaussian_kernel": 5' in params["map_postprocessing"]
    assert '"grid": 256' in params["map_postprocessing"]
    assert params["batch_size"] == 1 and params["subset"] == "dev"


def test_job_parameters():
    assert (job.GPU, job.ISSUE_CAP_USD, job.MAX_LAUNCHES) == ("L4", 1.5, 2)
    assert job.CUDA_ALLOC_CONF == "expandable_segments:True"
    assert job.RUNS_MOUNT == "/runs"
    assert RUN_TOLERANCE == 1e-5


def test_timeout_from_cap_launches_and_price(round_prices):
    assert job.job_timeout_s() == 750  # floor((1.5 / 2) / 0.001), test-only prices


def test_timeout_from_a_smaller_launch_cap(round_prices):
    assert job.job_timeout_s(0.5) == 500  # floor(0.5 / 0.001)
    assert job.job_timeout_s(0.75) == 750  # the share itself is allowed
    for bad in (0.0, -1.0, 0.76):
        with pytest.raises(ValueError, match="cap_usd"):
            job.job_timeout_s(bad)


def test_launch_refusal_uses_the_launch_cap(tmp_path, round_prices):
    job.write_record(
        job.record_path(tmp_path, RUN_ID, 1), {"run_id": RUN_ID, "cost_usd_upper": 0.8}
    )
    assert job.launch_refusal(tmp_path, RUN_ID, 0.5) is None  # 0.8 + 0.5 <= 1.5


def test_launch_refusal_counts_launches_and_cost(tmp_path, round_prices):
    assert job.launch_refusal(tmp_path, RUN_ID) is None
    job.write_record(
        job.record_path(tmp_path, RUN_ID, 1), {"run_id": RUN_ID, "cost_usd_upper": 0.1}
    )
    assert job.launch_refusal(tmp_path, RUN_ID) is None  # 0.1 + 0.75 <= 1.5
    job.write_record(job.record_path(tmp_path, "other-run", 1), {"run_id": "other-run"})
    job.write_record(
        job.record_path(tmp_path, RUN_ID, 2), {"run_id": RUN_ID, "cost_usd_upper": 0.1}
    )
    assert "allows 2" in job.launch_refusal(tmp_path, RUN_ID)


def test_launch_refusal_when_the_worst_case_passes_the_cap(tmp_path, round_prices):
    job.write_record(
        job.record_path(tmp_path, RUN_ID, 1), {"run_id": RUN_ID, "cost_usd_upper": 0.8}
    )
    assert "passes the cap" in job.launch_refusal(tmp_path, RUN_ID)  # 0.8 + 0.75 > 1.5


def test_record_is_never_overwritten(tmp_path):
    path = job.record_path(tmp_path, RUN_ID, 1)
    job.write_record(path, {"run_id": RUN_ID})
    with pytest.raises(FileExistsError):
        job.write_record(path, {"run_id": RUN_ID})


def test_check_checkpoint(round_prices):
    good = TrainMetadata.model_construct(
        resolution=392, cuda_alloc_conf=job.CUDA_ALLOC_CONF, submodule_commit=SHA40
    )
    assert job.check_checkpoint(good, CONFIG, SHA40) == []
    bad = TrainMetadata.model_construct(
        resolution=500, cuda_alloc_conf="", submodule_commit="e" * 40
    )
    problems = job.check_checkpoint(bad, CONFIG, SHA40)
    assert len(problems) == 3


def test_estimate(round_prices):
    assert job.estimate_usd(100.0, 50, 0.2) == pytest.approx(0.11)  # (100 + 10) s x $0.001
