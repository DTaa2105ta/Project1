"""Deployment watch: image-score drift as a population stability index (PSI) (Refs #38).

``score_drift(ref, new)`` compares the image scores seen in deployment (``new``) with a reference
sample, normally the **dev good** image scores of the deployed configuration
(``docs/architecture.md``, Monitoring). Nothing here is a metric of the protocol, and nothing
reads the holdout.

Convention (stated once, tested by hand-computed values):

* Bins: the ``n_bins - 1`` inner edges are the quantiles ``k / n_bins`` of ``ref``
  (``numpy.quantile``, linear interpolation); repeated edges (ties in ``ref``) are merged; the
  outer bins are open (``-inf`` / ``+inf``).
* A value equal to an edge falls in the bin **below** it (``numpy.digitize(..., right=True)``:
  bin ``i`` holds ``edges[i-1] < x <= edges[i]``).
* Proportions are clipped at ``eps`` (default ``1e-4``) before the log, so an empty bin gives a
  large but finite PSI.
* ``PSI = sum_i (p_new_i - p_ref_i) * ln(p_new_i / p_ref_i)``; 0 means the same binned
  distribution. Common rule of thumb [A]: < 0.1 stable, 0.1-0.25 watch, > 0.25 shifted.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DEFAULT_BINS = 10
DEFAULT_EPS = 1e-4


def _proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.digitize(values, edges, right=True), minlength=len(edges) + 1)
    return counts / counts.sum()


def score_drift(
    ref: Sequence[float],
    new: Sequence[float],
    n_bins: int = DEFAULT_BINS,
    eps: float = DEFAULT_EPS,
) -> float:
    """PSI of ``new`` against ``ref`` (see the module docstring for bins, ties and ``eps``).

    Raises ``ValueError`` for an empty sample, a non-finite value, ``n_bins < 2`` or ``eps``
    outside ``(0, 1)``.
    """
    r = np.asarray(ref, dtype=float).ravel()
    n = np.asarray(new, dtype=float).ravel()
    if r.size == 0 or n.size == 0:
        raise ValueError("ref and new must both be non-empty")
    if not (np.isfinite(r).all() and np.isfinite(n).all()):
        raise ValueError("scores must be finite")
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    if not 0 < eps < 1:
        raise ValueError(f"eps must be in (0, 1), got {eps}")
    edges = np.unique(np.quantile(r, np.arange(1, n_bins) / n_bins))
    p_ref = np.clip(_proportions(r, edges), eps, None)
    p_new = np.clip(_proportions(n, edges), eps, None)
    return float(np.sum((p_new - p_ref) * np.log(p_new / p_ref)))
