"""Image score from one anomaly map: the mean of the top k pixels (plan 7.1, 7.6).

Used by the GPU forward pass (``model.dinomaly2_adapter``) and by the CPU side of inference
(``pipeline.inference``), so both compute the same score from the same rule.
"""

from __future__ import annotations

import math

import numpy as np

# Aggregation name -> fraction of the map's pixels averaged (top k, k = floor(n * fraction); None =
# the single maximum pixel). Upstream int(n * ratio) [P]; floor [A]. The keys must equal the
# config's `aggregations` (the inference job stops otherwise: pipeline.inference.check_rules).
AGGREGATION_RULES: dict[str, float | None] = {"top_1pct": 0.01, "top_0.1pct": 0.001, "max": None}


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
