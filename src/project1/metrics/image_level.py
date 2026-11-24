"""Image-level metrics: I-AUROC and FNR at a fixed FPR (task #9).

Score and label conventions (``_docs/architecture.md``): a higher score is more anomalous,
label 1 = defective, 0 = good, one entry per image. Results never depend on image order and are
the same for numpy arrays and Python lists. The FPR target is a parameter: the caller reads
``fpr_targets`` from the frozen config; nothing here reads the config or hard-codes an FPR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from project1.metrics.operating_point import threshold_at_fpr
from project1.validation import check_rate, check_scores_labels


@dataclass(frozen=True)
class FnrAtFpr:
    """FNR at a target FPR, with the operating point that produced it.

    ``fpr`` is the FPR actually achieved (never above the target); ``threshold`` is the value
    for ``score >= threshold`` = predicted defective.
    """

    fnr: float
    fpr: float
    threshold: float


def i_auroc(scores: object, labels: object) -> float:
    """Area under the ROC curve of image scores, in [0, 1].

    Higher score = more anomalous; label 1 = defective, 0 = good. The value is the probability
    that a random defective image scores higher than a random good one; a tied (defective,
    good) pair counts 0.5, exactly as ``sklearn.metrics.roc_auc_score``.

    Raises ``ValueError`` for empty or mismatched arrays, NaN/inf scores, labels outside
    {0, 1}, or a sample with only one class.
    """
    s, y = check_scores_labels(scores, labels)
    return float(roc_auc_score(y, s))


def fnr_at_fpr(scores: object, labels: object, fpr_target: float) -> FnrAtFpr:
    """False-negative rate of the images at the operating point for ``fpr_target``.

    Convention (defined once in :mod:`project1.metrics.operating_point`): an image is predicted
    defective when ``score >= threshold``. The achieved FPR is the **largest achievable FPR that
    does not exceed** ``fpr_target``; tied scores always flip together, so a threshold never
    splits a tie. Of the thresholds with that FPR the lowest is used, so the result is the ROC
    curve (``sklearn.metrics.roc_curve``) at the achieved FPR: ``FNR = 1 - TPR``, consistent
    with :func:`i_auroc`. When the target cannot be hit exactly (10 good images, target 0.05:
    FPR steps are 0.1, so FPR 0 is used) the conservative point is returned and ``fpr`` is below
    the target. A target of 0 flags no good image; a target of 1 flags every image.

    ``FNR = (defective images with score < threshold) / (defective images)``.
    Returns :class:`FnrAtFpr` (``fnr``, achieved ``fpr``, ``threshold``). Raises ``ValueError``
    for the invalid inputs of :func:`i_auroc` and for ``fpr_target`` outside [0, 1].
    """
    target = check_rate(fpr_target, "fpr_target")
    s, y = check_scores_labels(scores, labels)
    defective = s[y == 1]
    point = threshold_at_fpr(s[y == 0], target, other_scores=defective)
    fnr = float(np.count_nonzero(defective < point.threshold)) / defective.size
    return FnrAtFpr(fnr=fnr, fpr=point.fpr, threshold=point.threshold)
