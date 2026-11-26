"""Threshold for a target FPR: the one definition used by every FNR-at-FPR number (task #9).

Convention (stated once, reused by #11 recall by size and #27 calibration)
--------------------------------------------------------------------------
* An item is predicted defective when ``score >= threshold``.
* The **FPR** is fixed by the good items alone: with ``n`` good items the achievable FPRs are
  ``k / n``, and ``k_max = floor(fpr_target * n)`` is the most good items allowed at or above
  the threshold (a 1e-9 relative snap guards against ``0.07 * 100 = 7.000000000000001`` style
  float noise). The achieved FPR is the **largest achievable FPR that does not exceed**
  ``fpr_target``.
* Tied scores always flip together: a threshold never splits a tie. If the tie group around the
  ``k_max``-th highest good score would push the count above ``k_max``, the whole group stays
  unflagged and the achieved FPR drops to the next step below.
* Many thresholds give that same FPR. The one returned is the **lowest** of them, so the
  threshold is the smallest observed score that is above the highest unflagged good score; this
  is the point of the ROC curve (``sklearn.metrics.roc_curve``) at the achieved FPR, which has
  the largest TPR, i.e. the smallest FNR, for that FPR. The same rule applies at every FPR:
  - If every good item may be flagged (``k_max >= n``) the threshold is the smallest observed
    score (everything flagged).
  - If no good item may be flagged (achieved FPR 0) it is the smallest observed score above the
    highest good score.
  - If no observed score lies above the highest unflagged good score (only possible at FPR 0:
    no defective scores above every good), nothing can be flagged and the threshold is the next
    float above the highest good score.
* "Observed scores" are the good scores plus ``other_scores`` (the defective scores) when given.
  Without ``other_scores`` the threshold depends on the good scores alone, which is what a
  deployed threshold built from good images needs (#27).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from project1.core.validation import as_score_array, check_rate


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


def threshold_at_fpr(
    good_scores: object, fpr_target: float, other_scores: object = None
) -> OperatingPoint:
    """Threshold and achieved FPR for ``fpr_target``.

    ``good_scores``: 1-D finite scores of good items (higher = more anomalous).
    ``fpr_target``: in [0, 1]; a target of 0 flags no good item.
    ``other_scores``: optional 1-D finite scores of the other (defective) items. They do not
    change the FPR; they let the threshold sit at the lowest value with that FPR (module
    docstring), so the FNR matches the ROC curve.

    Convention: see the module docstring (``score >= threshold``, largest FPR not above the
    target, ties flip together, lowest threshold for that FPR). Raises ``ValueError`` for
    invalid input.
    """
    target = check_rate(fpr_target, "fpr_target")
    good = np.sort(as_score_array(good_scores, "good_scores"))[::-1]  # descending
    observed = good
    if other_scores is not None:
        observed = np.concatenate([good, as_score_array(other_scores, "other_scores")])
    n = good.size
    k_max = _max_flagged(target, n)
    if k_max >= n:
        return OperatingPoint(threshold=float(observed.min()), fpr=1.0)
    first_blocked = good[k_max]  # the first good item that may NOT be flagged
    n_flagged = int(np.count_nonzero(good > first_blocked))  # whole tie groups above it
    above = observed[observed > first_blocked]
    if above.size == 0:  # nothing can be flagged (n_flagged is 0 here)
        return OperatingPoint(threshold=float(np.nextafter(good[0], np.inf)), fpr=0.0)
    return OperatingPoint(threshold=float(above.min()), fpr=n_flagged / n)
