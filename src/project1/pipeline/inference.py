"""CPU side of the dev inference (task #21): image scores, checks, rows and the attempt files.

The GPU job ``modal_jobs/infer_dev.py`` produces one post-processed anomaly map per dev image
(``project1.dinomaly2_adapter.infer_images``: bilinear to ``MAP_GRID`` x ``MAP_GRID``, Gaussian
5x5 sigma 4); everything after that is numpy and lives here, so a CPU test reaches it:

* :func:`aggregate` / :func:`image_scores`: the image-level score of a map under an aggregation;
* :func:`check_finite`: no NaN/inf in a map or a score (the error names the image id);
* :func:`write_attempt`: ``maps.npy``, ``maps_index.json``, ``scores.json`` and
  ``inference_metadata.json`` through the ``project1.contracts`` writers, nothing if a check fails;
* :func:`read_back`: every file read again with the contract readers (dev-only check included);
* :func:`compare_attempts`: the run-to-run check of two ``scores.json`` files.

Aggregation rule (plan 7.1, 7.6; upstream ``utils.evaluation_batch`` [P]): the score of a map
under an aggregation with fraction ``f`` is the **mean of the top k pixels** of the 256 x 256 map,
``k = floor(n_pixels * f)`` (upstream ``int(n * ratio)`` [P]; floor [A]); the fraction ``None``
means ``k = 1``, i.e. the maximum pixel. The fractions are
``project1.dinomaly2_adapter.AGGREGATION_RULES``; its keys must equal the config's ``aggregations``
(in order). Ties do not matter: the top-k values are the same whichever tied pixel is taken. The
mean is computed in float64 on the float32 map, so a score file can be recomputed exactly from
``maps.npy``. Maps are written before and independently of any aggregation, so a metric computed
on the maps (AU-PRO) cannot depend on the aggregation (plan 7.6 [A], checked in
``tests/test_inference.py``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from project1.core.contracts import (
    MAP_DTYPE,
    MAPS_FILE,
    MAPS_INDEX_FILE,
    SCORES_FILE,
    ContractError,
    InferenceMetadata,
    ProvenanceBase,
    ScoreRow,
    ScoresFile,
    assert_dev_only,
    read_inference_metadata,
    read_maps,
    read_scores,
    split_index,
    write_inference_metadata,
    write_maps,
    write_scores,
)
from project1.core.contracts.paths import INFERENCE_METADATA_FILE
from project1.core.contracts.scores import SPLIT_LABELS
from project1.model.dinomaly2_adapter import AGGREGATION_RULES

RUN_TOLERANCE = 1e-5  # [A] owner-approved 2026-11-25 (block P4a): max |score difference| per image


class InferenceError(RuntimeError):
    """A check of the inference outputs failed; no contract file was written."""


def top_k_count(n_pixels: int, fraction: float | None) -> int:
    """``k`` of the rule: ``floor(n_pixels * fraction)``, ``1`` for ``None`` (the maximum).

    Raises ``ValueError`` when ``k`` would be 0 or more than ``n_pixels``.
    """
    k = 1 if fraction is None else math.floor(n_pixels * fraction)
    if not 1 <= k <= n_pixels:
        raise ValueError(f"fraction {fraction!r} of {n_pixels} pixels gives k = {k}")
    return k


def aggregate(amap: np.ndarray, fraction: float | None) -> float:
    """Mean of the top ``top_k_count(amap.size, fraction)`` pixels of ``amap`` (float64)."""
    flat = np.asarray(amap).ravel()
    k = top_k_count(flat.size, fraction)
    return float(np.mean(np.partition(flat, flat.size - k)[flat.size - k :], dtype=np.float64))


def check_rules(aggregations: Sequence[str], rules: Mapping[str, Any] = AGGREGATION_RULES) -> None:
    """Raise ``InferenceError`` unless the keys of ``rules`` equal ``aggregations`` in order."""
    if list(rules) != list(aggregations):
        raise InferenceError(
            f"AGGREGATION_RULES keys {list(rules)} differ from the config's aggregations "
            f"{list(aggregations)}; the job stops"
        )


def image_scores(
    amap: np.ndarray, aggregations: Sequence[str], rules: Mapping[str, Any] = AGGREGATION_RULES
) -> dict[str, float]:
    """``{aggregation: aggregate(amap, rules[aggregation])}`` for each requested aggregation."""
    return {name: aggregate(amap, rules[name]) for name in aggregations}


def scores_for(
    maps: np.ndarray, aggregations: Sequence[str], rules: Mapping[str, Any] = AGGREGATION_RULES
) -> list[dict[str, float]]:
    """One :func:`image_scores` dict per map (row) of ``maps``."""
    return [image_scores(m, aggregations, rules) for m in maps]


def check_finite(
    image_ids: Sequence[str], maps: np.ndarray, scores: Sequence[Mapping[str, float]]
) -> None:
    """Raise ``InferenceError`` naming every image whose map or score has a NaN or an inf."""
    if len(image_ids) != len(maps) or len(image_ids) != len(scores):
        raise InferenceError(
            f"{len(image_ids)} ids, {len(maps)} maps and {len(scores)} score rows differ in count"
        )
    bad = []
    for image_id, amap, row in zip(image_ids, maps, scores, strict=True):
        if not np.isfinite(amap).all():
            bad.append(f"{image_id} (map)")
        bad += [f"{image_id} (score {k} = {v})" for k, v in row.items() if not math.isfinite(v)]
    if bad:
        raise InferenceError("non-finite inference output, no file written: " + "; ".join(bad[:20]))


def score_rows(
    image_ids: Sequence[str],
    scores: Sequence[Mapping[str, float]],
    split: Mapping[str, Any] | str | Path,
) -> list[ScoreRow]:
    """Rows of ``scores.json``: class and label of each id read from ``split.json``."""
    index = split_index(split)
    return [
        ScoreRow(
            image_id=i,
            class_=index[i]["class"],
            label=SPLIT_LABELS[index[i]["label"]],
            scores=dict(row),
        )
        for i, row in zip(image_ids, scores, strict=True)
    ]


def write_attempt(
    directory: str | Path,
    *,
    provenance: ProvenanceBase,
    image_ids: Sequence[str],
    maps: np.ndarray,
    scores: Sequence[Mapping[str, float]],
    aggregations: Sequence[str],
    metadata: InferenceMetadata,
    split: Mapping[str, Any] | str | Path,
) -> None:
    """Write the four files of one attempt; checks first, so a failure writes nothing.

    ``image_ids`` must be sorted (the contract order) and dev ids only; ``maps`` is
    ``(n, MAP_GRID, MAP_GRID)`` float32; ``scores[i]`` holds the scores of ``image_ids[i]`` under
    exactly ``aggregations``. Raises ``InferenceError`` for a NaN/inf or a provenance mismatch and
    ``ContractError`` for a contract violation (holdout id, wrong shape, existing file).
    """
    directory = Path(directory)
    image_ids = list(image_ids)
    check_finite(image_ids, maps, scores)
    assert_dev_only(image_ids, split, source="inference image_ids")
    base = provenance.model_dump()
    if {k: getattr(metadata, k) for k in base} != base:
        raise InferenceError("the provenance of the metadata differs from that of the maps")
    targets = [
        directory / n for n in (MAPS_FILE, MAPS_INDEX_FILE, SCORES_FILE, INFERENCE_METADATA_FILE)
    ]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise ContractError(f"{directory}: {existing} exist; an attempt is never overwritten")
    rows = score_rows(image_ids, scores, split)
    scores_file = ScoresFile(**base, aggregations=list(aggregations), rows=rows)
    write_maps(directory, provenance, image_ids, maps, split=split)
    write_scores(directory / SCORES_FILE, scores_file, split=split)
    write_inference_metadata(directory / INFERENCE_METADATA_FILE, metadata)


def read_back(
    directory: str | Path,
    *,
    split: Mapping[str, Any] | str | Path,
    config_hash: str,
    split_hash: str,
) -> dict:
    """Read the four files with the contract readers; return a summary (raises on any problem)."""
    directory = Path(directory)
    maps = read_maps(directory, split=split, config_hash=config_hash, split_hash=split_hash)
    scores = read_scores(
        directory / SCORES_FILE, split=split, config_hash=config_hash, split_hash=split_hash
    )
    meta = read_inference_metadata(
        directory / INFERENCE_METADATA_FILE, config_hash=config_hash, split_hash=split_hash
    )
    assert_dev_only(scores.image_ids(), split, source=f"{directory / SCORES_FILE}")
    if maps.index.image_ids != scores.image_ids():
        raise InferenceError(f"{directory}: the ids of the maps and of the scores differ")
    if meta.n_images != len(scores.rows) or maps.maps.dtype != MAP_DTYPE:
        raise InferenceError(f"{directory}: n_images or the map dtype disagrees with the files")
    return {
        "maps_shape": list(maps.maps.shape),
        "maps_dtype": maps.maps.dtype.name,
        "score_rows": len(scores.rows),
        "aggregations": list(scores.aggregations),
        "inference_metadata": meta.model_dump(mode="json"),
        "dev_only": True,
    }


@dataclass(frozen=True)
class Comparison:
    """Largest absolute score difference between two attempts, and where it is."""

    max_abs_diff: float
    image_id: str
    aggregation: str
    tolerance: float

    @property
    def within(self) -> bool:
        return self.max_abs_diff <= self.tolerance

    def text(self, first: str, second: str) -> str:
        verdict = "within" if self.within else "EXCEEDS"
        return (
            f"run-to-run {first} vs {second}: largest |score difference| {self.max_abs_diff!r} "
            f"(image {self.image_id}, {self.aggregation}); tolerance {self.tolerance!r}: {verdict}"
        )


def compare_attempts(
    first: ScoresFile, second: ScoresFile, tolerance: float = RUN_TOLERANCE
) -> Comparison:
    """Compare every image score of two score files (same ids and aggregations required)."""
    if first.image_ids() != second.image_ids() or first.aggregations != second.aggregations:
        raise InferenceError("the two score files differ in image ids or aggregations")
    if not first.rows:
        raise InferenceError("the score files have no rows to compare")
    best = (-1.0, "", "")
    for a, b in zip(first.rows, second.rows, strict=True):
        for name in first.aggregations:
            diff = abs(a.scores[name] - b.scores[name])
            if diff > best[0]:  # first image and aggregation in file order on a tie
                best = (diff, a.image_id, name)
    return Comparison(best[0], best[1], best[2], tolerance)
