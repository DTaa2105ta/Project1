"""Thresholds file header (task #47): provenance block and the encoding of +infinity.

The content of ``thresholds.json`` (targets, achieved rates, counts, ...) is owned by #27; this
module fixes only what #27 left open: the provenance block (it **includes** ``aggregation``) and how
+infinity is written. JSON has no infinity, so a threshold of +infinity (no image falls in that
state) is the string ``INF_TOKEN``. Only ``THRESHOLD_FIELDS`` may carry it; ``-inf``, NaN and a bare
``null`` are errors. Decision rule (same as #9, #27): OK below ``t_review``, REVIEW from
``t_review`` up to but not including ``t_ng``, NG from ``t_ng`` (``score >= threshold``);
``t_review <= t_ng``, equal means the REVIEW band is empty. Extra fields (the content of #27) are
carried through as they are and must be finite JSON values.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any

from pydantic import BeforeValidator, ConfigDict, model_validator

from project1.core.contracts.provenance import (
    Provenance,
    dump_model,
    load_model,
    write_json,
)

THRESHOLDS_FILE = "thresholds.json"
INF_TOKEN = "+inf"
THRESHOLD_FIELDS = ("t_review", "t_ng")


def encode_threshold(value: float) -> float | str:
    """A finite float stays; +infinity becomes ``INF_TOKEN``; NaN and -inf are errors."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"threshold must be a number, got {value!r}")
    if math.isnan(value) or value == -math.inf:
        raise ValueError(f"threshold {value} is not allowed (only finite values and +inf)")
    return INF_TOKEN if value == math.inf else float(value)


def decode_threshold(value: Any) -> float:
    """Inverse of ``encode_threshold`` for a JSON value; ``null``, ``-inf``, NaN are errors."""
    if isinstance(value, str):
        if value != INF_TOKEN:
            raise ValueError(f"threshold string must be {INF_TOKEN!r}, got {value!r}")
        return math.inf
    if value is None or isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"threshold must be a finite number or {INF_TOKEN!r}, got {value!r}")
    if math.isnan(value) or value == -math.inf:
        raise ValueError(f"threshold {value} is not allowed (only finite values and +inf)")
    return float(value)


Threshold = Annotated[float, BeforeValidator(decode_threshold)]


class ThresholdsHeader(Provenance):
    model_config = ConfigDict(extra="allow", strict=True, populate_by_name=True)

    t_review: Threshold
    t_ng: Threshold

    @model_validator(mode="after")
    def _ordered(self) -> ThresholdsHeader:
        if self.t_review > self.t_ng:
            raise ValueError(f"field 't_review': {self.t_review} is above t_ng {self.t_ng}")
        return self


def write_thresholds_header(path: str | Path, header: ThresholdsHeader) -> None:
    """Write the header (and any extra fields of #27's content); ``+inf`` is encoded."""
    data = dump_model(header)
    for name in THRESHOLD_FIELDS:
        data[name] = encode_threshold(data[name])
    write_json(path, data)


def read_thresholds_header(
    path: str | Path, *, config_hash: str | None, split_hash: str | None
) -> ThresholdsHeader:
    return load_model(path, ThresholdsHeader, config_hash=config_hash, split_hash=split_hash)
