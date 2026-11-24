"""Threshold for a target FPR: the one definition used by every FNR-at-FPR number (task #9).

Convention (stated once, reused by #11 recall by size and #27 calibration)
--------------------------------------------------------------------------
* An item is predicted defective when ``score >= threshold``.
* The threshold depends on the **good** scores only. It is the one giving the **largest
  achievable FPR that does not exceed** ``fpr_target``. With ``n`` good items the achievable
  FPRs are ``k / n``; ``k_max = floor(fpr_target * n)`` is the most good items allowed above the
  threshold (a 1e-9 relative snap guards against ``0.07 * 100 = 7.000000000000001`` style
  float noise).
* Tied scores always flip together: a threshold never splits a tie. If the tie group around the
  ``k_max``-th highest good score would push the count above ``k_max``, the whole group stays
  unflagged and the achieved FPR drops to the next step below.
* Among thresholds that give the same FPR, the highest one that is an actual good score is
  returned (``count(good >= threshold) / n`` is then exact). If no good item may be flagged
  (achieved FPR 0) the threshold is the next float above the highest good score, so every good
  item is below it and the defects above the goods are still flagged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from project1.validation import as_score_array, check_rate


@dataclass(frozen=True)
class OperatingPoint:
    """A threshold and the FPR it actually gives on the good scores it was built from.

    ``fpr`` is ``count(good >= threshold) / n_good`` and is never above the requested target.
    """

    threshold: float
    fpr: float


def _max_flagged(fpr_target: float, n: int) -> int:
    """``floor(fpr_target * n)``, snapping values within 1e-9 (relative) of an integer to it."""
    x = fpr_target * n
    nearest = round(x)
    if abs(x - nearest) <= 1e-9 * max(1.0, nearest):
        return int(nearest)
    return math.floor(x)


def threshold_at_fpr(good_scores: object, fpr_target: float) -> OperatingPoint:
    """Threshold and achieved FPR for ``fpr_target`` on the scores of good items.

    ``good_scores``: 1-D finite scores of good items only (higher = more anomalous).
    ``fpr_target``: in [0, 1]; a target of 0 flags no good item.

    Convention: see the module docstring (``score >= threshold``, largest FPR not above the
    target, ties flip together). Raises ``ValueError`` for invalid input.
    """
    target = check_rate(fpr_target, "fpr_target")
    good = np.sort(as_score_array(good_scores, "good_scores"))[::-1]  # descending
    n = good.size
    k_max = _max_flagged(target, n)
    if k_max >= n:
        return OperatingPoint(threshold=float(good[-1]), fpr=1.0)
    first_blocked = good[k_max]  # the first good item that may NOT be flagged
    n_flagged = int(np.count_nonzero(good > first_blocked))  # whole tie groups above it
    if n_flagged == 0:
        return OperatingPoint(threshold=float(np.nextafter(good[0], np.inf)), fpr=0.0)
    return OperatingPoint(threshold=float(good[n_flagged - 1]), fpr=n_flagged / n)
