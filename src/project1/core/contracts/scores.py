"""The score file ``scores.json`` (task #47): one row per dev image, one score per aggregation.

Written by #21, read by #22, #28, #30, #45. Conventions: score higher = more anomalous; label 1 =
defective, 0 = good; a decision is ``score >= threshold``. Rows are sorted by ``image_id`` (Unicode
code point, ``sort_rows``), so the order is the same as ``image_ids`` of the map index. Scores are
float64, finite; a NaN, an inf or a missing aggregation key is an error naming the image id. The
file carries dev ids only (``assert_dev_only``), and each row's class and label must agree with
``split.json``. Aggregation names are the entries of the config's ``aggregations`` and are never
spelled in this module.

In memory, ``ScoresFile.scores_array(name)`` is a 1-D float64 array and ``labels_array()`` a 1-D
int64 array of 0/1, ready for the metric functions without conversion.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field, field_validator, model_validator

from project1.core.contracts.dev_only import assert_dev_only, split_index, split_sha256
from project1.core.contracts.provenance import (
    ContractError,
    ContractModel,
    ProvenanceBase,
    dump_model,
    fail,
    load_model,
    write_json,
)
from project1.core.split import CLASSES

SCORES_FILE = "scores.json"
LABEL_DEFECTIVE = 1
LABEL_GOOD = 0
SPLIT_LABELS = {"defective": LABEL_DEFECTIVE, "good": LABEL_GOOD}  # strings of split.json
SCORE_DTYPE = np.dtype(np.float64)
LABEL_DTYPE = np.dtype(np.int64)


class ScoreRow(ContractModel):
    image_id: str
    class_: Annotated[str, Field(alias="class")]
    label: int
    scores: dict[str, float]

    @field_validator("class_")
    @classmethod
    def _class(cls, v: str) -> str:
        if v not in CLASSES:
            raise ValueError(f"{v!r} is not one of {list(CLASSES)}")
        return v

    @field_validator("label")
    @classmethod
    def _label(cls, v: int) -> int:
        if isinstance(v, bool) or v not in (LABEL_GOOD, LABEL_DEFECTIVE):
            raise ValueError(f"label must be 0 (good) or 1 (defective), got {v!r}")
        return v

    @model_validator(mode="after")
    def _finite(self) -> ScoreRow:
        for name, value in self.scores.items():
            if not np.isfinite(value):
                raise ValueError(
                    f"image {self.image_id!r}: score {name!r} is {value}; "
                    "NaN and inf are not allowed"
                )
        return self


def sort_rows(rows: list[ScoreRow]) -> list[ScoreRow]:
    """Rows in the file order: ascending ``image_id`` by Unicode code point."""
    return sorted(rows, key=lambda r: r.image_id)


class ScoresFile(ProvenanceBase):
    aggregations: list[str]
    rows: list[ScoreRow]

    @model_validator(mode="after")
    def _consistent(self) -> ScoresFile:
        if not self.aggregations or len(set(self.aggregations)) != len(self.aggregations):
            raise ValueError("field 'aggregations': must be a non-empty list without duplicates")
        wanted = set(self.aggregations)
        seen: set[str] = set()
        for i, row in enumerate(self.rows):
            if row.image_id in seen:
                raise ValueError(f"field 'rows[{i}].image_id': duplicate image id {row.image_id!r}")
            seen.add(row.image_id)
            if set(row.scores) != wanted:
                missing = sorted(wanted - set(row.scores))
                extra = sorted(set(row.scores) - wanted)
                raise ValueError(
                    f"field 'rows[{i}].scores': image {row.image_id!r} has missing keys {missing} "
                    f"and unexpected keys {extra} (aggregations are {self.aggregations})"
                )
        return self

    def image_ids(self) -> list[str]:
        return [r.image_id for r in self.rows]

    def labels_array(self) -> np.ndarray:
        """1-D int64 array of 0/1, in row order."""
        return np.array([r.label for r in self.rows], dtype=LABEL_DTYPE)

    def scores_array(self, aggregation: str) -> np.ndarray:
        """1-D float64 array, one entry per image, in row order."""
        if aggregation not in self.aggregations:
            raise ContractError(
                f"aggregation {aggregation!r} is not in this file's aggregations "
                f"{self.aggregations}"
            )
        return np.array([r.scores[aggregation] for r in self.rows], dtype=SCORE_DTYPE)


def _check_rows_against_split(
    path: str | Path, rows: list[ScoreRow], split: Mapping[str, Any] | str | Path
) -> None:
    ids = [r.image_id for r in rows]
    assert_dev_only(ids, split, source=f"{path}: field 'rows.image_id'")
    index = split_index(split)
    for i, row in enumerate(rows):
        entry = index[row.image_id]
        if entry["class"] != row.class_:
            raise fail(
                path,
                f"rows[{i}].class",
                f"image {row.image_id!r} is {entry['class']} in split.json",
            )
        if SPLIT_LABELS[entry["label"]] != row.label:
            raise fail(
                path,
                f"rows[{i}].label",
                f"image {row.image_id!r} is {entry['label']} in split.json",
            )


def write_scores(
    path: str | Path, scores: ScoresFile, *, split: Mapping[str, Any] | str | Path
) -> None:
    """Write ``scores`` (rows sorted by ``sort_rows``); refuses holdout ids and an existing file."""
    ordered = scores.model_copy(update={"rows": sort_rows(scores.rows)})
    _check_rows_against_split(path, ordered.rows, split)
    write_json(path, dump_model(ordered))


def read_scores(
    path: str | Path,
    *,
    split: Mapping[str, Any] | str | Path,
    config_hash: str | None,
    split_hash: str | None = None,
) -> ScoresFile:
    """Read a score file; ``split_hash`` defaults to the ``sha256`` key of ``split``."""
    if split_hash is None:
        split_hash = split_sha256(split)
    scores = load_model(path, ScoresFile, config_hash=config_hash, split_hash=split_hash)
    ids = scores.image_ids()
    if ids != sorted(ids):
        raise fail(path, "rows", "rows are not sorted by image_id (Unicode code point)")
    _check_rows_against_split(path, scores.rows, split)
    return scores
