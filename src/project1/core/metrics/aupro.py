"""AU-PRO: area under the per-region-overlap curve up to an FPR limit (task #10).

Inputs: ``N`` anomaly maps and ``N`` binary masks of shape ``(N, H, W)``; a higher score is more
anomalous and mask value 1 is defect. ``H`` and ``W`` are free, so the same function serves every
resolution (392, 644, 1022). Good images (empty masks) belong in the stack: their pixels count
towards the FPR. The limit is a parameter (the caller asks for 0.05 and 0.30); nothing here reads
the config.

Definitions (a pixel is *flagged* at threshold ``t`` when ``score >= t``):

* A **region** is a connected component of a mask, 8-connected
  (:mod:`project1.metrics.regions`; same as the reference code).
* ``PRO(t)`` is the mean over **all** regions of all images of the fraction of the region's
  pixels that are flagged. Every region weighs the same, whatever its size or image.
* ``FPR(t)`` is the fraction of the pixels outside any mask, over all images (good ones too),
  that are flagged.
* ``AU-PRO@L`` is the integral of ``PRO`` over ``FPR`` from 0 to ``L`` divided by ``L``, so it lies
  in [0, 1] (1 = every region fully flagged before the FPR leaves 0).

Curve convention. The curve has one point ``(FPR(t), PRO(t))`` for every distinct score ``t``
that occurs in the data, plus ``(0, 0)`` (``t`` above every score); tied scores flip together
and are never split. Consecutive points are joined by straight lines (trapezoid rule). Where
several points share one FPR the curve is vertical there and adds no area. The curve rarely
passes through ``FPR = L`` exactly: the integral stops at ``L`` with **linear interpolation**
between the last point at or below ``L`` and the first point above it. A constant map has the
points ``(0, 0)`` and ``(1, 1)`` only, so its AU-PRO@L is ``L / 2``.

This is the exact curve, not the 100-threshold sampled curve of the public reference code
(MVTec AD evaluation, as in ``adeval/au_pro.py`` of Dinomaly2). The two agree up to the
sampling error recorded in ``tests/metrics/test_aupro.py``. Only the pixels with the highest
scores outside the masks are sorted: the ``floor(L * n) + 2`` largest of the ``n`` pixels
outside every mask, so memory stays about one copy of those pixels' scores (see "Cost").

Cost [M], 100 random maps of 1022 x 1022 (104 M pixels), 34 images with 1 to 3 small defects
(7,078 defect pixels), one thread, Windows 11, Python 3.12, numpy 2.5. The memory is the extra
peak over the input stack (``tracemalloc``):

* float32 maps: L = 0.05 took 2.4 s and 538 MB; L = 0.30 took 4.9 s and 857 MB.
* float64 maps: L = 0.05 took 3.1 s and 977 MB; L = 0.30 took 7.0 s and 1,659 MB.

This is well under the "few GB or minutes" bound, so the exact curve is used and there is no
binned approximation. The cost grows with L (the number of sorted pixels is about ``L * n``).
"""

from __future__ import annotations

import numpy as np

from project1.core.metrics.regions import label_regions
from project1.core.validation import check_maps_and_masks, check_positive_rate


def au_pro(anomaly_maps: object, masks: object, fpr_limit: float) -> float:
    """AU-PRO at ``fpr_limit``, a float in [0, 1] (definitions in the module docstring).

    ``anomaly_maps`` and ``masks`` are ``(N, H, W)`` arrays; masks hold 0/1 (or bool). The result
    does not depend on image order, nor on any strictly increasing transform of the scores
    (only the order of the scores matters).

    Raises ``ValueError`` for a shape mismatch or an empty stack, NaN/inf in a map, a mask
    value other than 0 and 1, ``fpr_limit`` outside (0, 1], masks with no defect pixel at all
    (no region to measure), or masks that cover every pixel (no pixel to measure the FPR on).
    """
    limit = check_positive_rate(fpr_limit, "fpr_limit")
    maps, bin_masks = check_maps_and_masks(anomaly_maps, masks)
    ok_scores, defect_scores, defect_weights, n_regions = _collect(maps, bin_masks)
    if n_regions == 0:
        raise ValueError("masks contain no defect pixel: AU-PRO has no region to measure")
    if ok_scores.size == 0:
        raise ValueError("masks cover every pixel: AU-PRO has no pixel to measure the FPR on")
    fpr, pro = _curve(ok_scores, defect_scores, defect_weights, n_regions, limit)
    return _area_up_to(fpr, pro, limit)


def _collect(maps: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Split the scores into pixels outside every mask and pixels inside a region.

    Returns ``(ok_scores, defect_scores, defect_weights, n_regions)``: ``ok_scores`` holds the
    scores outside any mask (one copy, input dtype); ``defect_weights[i]`` is ``1 / size`` of
    the region defect pixel ``i`` belongs to, so the weights of one region sum to 1.
    """
    n_ok = int(masks.size - np.count_nonzero(masks))
    ok_scores = np.empty(n_ok, dtype=maps.dtype)
    scores_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    filled = 0
    n_regions = 0
    for image_map, mask in zip(maps, masks, strict=True):
        outside = ~mask
        k = int(np.count_nonzero(outside))
        ok_scores[filled : filled + k] = image_map[outside]
        filled += k
        if k == mask.size:
            continue  # good image: no region
        labels, count = label_regions(mask)
        n_regions += count
        in_region = labels > 0
        region_of_pixel = labels[in_region]
        sizes = np.bincount(region_of_pixel, minlength=count + 1)
        scores_parts.append(image_map[in_region])
        weight_parts.append(1.0 / sizes[region_of_pixel])
    if scores_parts:
        defect_scores = np.concatenate(scores_parts)
        defect_weights = np.concatenate(weight_parts)
    else:
        defect_scores = np.empty(0, dtype=maps.dtype)
        defect_weights = np.empty(0, dtype=np.float64)
    return ok_scores, defect_scores, defect_weights, n_regions


def _curve(
    ok_scores: np.ndarray,
    defect_scores: np.ndarray,
    defect_weights: np.ndarray,
    n_regions: int,
    limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Points ``(FPR, PRO)`` of the curve, FPR non-decreasing, up to the first FPR above ``limit``.

    Thresholds come from the ``m`` highest outside-mask scores and from the defect scores not
    below the lowest of those ``m``. ``m = floor(limit * n) + 2`` (at most ``n``) guarantees that
    the lowest of them has an FPR above ``limit`` (unless ``limit`` is 1), so the first point
    above the limit is present for the interpolation, and every threshold above it has its
    exact FPR. The curve starts at ``(0, 0)``.
    """
    n_ok = ok_scores.size
    m = min(n_ok, int(np.floor(limit * n_ok)) + 2)
    ok_scores.partition(n_ok - m)  # the m highest end up in the tail, in any order
    top = np.sort(ok_scores[n_ok - m :])
    lowest = top[0]
    # Outside-mask pixels flagged when the threshold is the lowest of the m: ties may reach below.
    n_flagged_at_lowest = m + int(np.count_nonzero(ok_scores[: n_ok - m] == lowest))

    kept = defect_scores >= lowest
    thresholds = np.unique(np.concatenate([top, defect_scores[kept]]))[::-1]  # descending

    n_flagged = m - np.searchsorted(top, thresholds, side="left")
    n_flagged[-1] = n_flagged_at_lowest  # thresholds[-1] is `lowest`
    fpr = n_flagged / n_ok

    order = np.argsort(defect_scores, kind="stable")
    weights_by_score = defect_weights[order]  # ascending score
    flagged_weight = np.concatenate([[0.0], np.cumsum(weights_by_score[::-1])])  # top-k sums
    n_defect_flagged = defect_scores.size - np.searchsorted(
        defect_scores[order], thresholds, side="left"
    )
    pro = flagged_weight[n_defect_flagged] / n_regions

    return np.concatenate([[0.0], fpr]), np.concatenate([[0.0], pro])


def _area_up_to(fpr: np.ndarray, pro: np.ndarray, limit: float) -> float:
    """Area of the curve for ``FPR <= limit`` (interpolated at ``limit``), divided by ``limit``."""
    last = int(np.searchsorted(fpr, limit, side="right")) - 1  # last point at or below the limit
    area = float(np.sum(0.5 * (pro[1 : last + 1] + pro[:last]) * np.diff(fpr[: last + 1])))
    if fpr[last] < limit:
        # A point above the limit exists: the lowest threshold has FPR > limit (see `_curve`).
        slope = (pro[last + 1] - pro[last]) / (fpr[last + 1] - fpr[last])
        pro_at_limit = pro[last] + slope * (limit - fpr[last])
        area += 0.5 * (pro[last] + pro_at_limit) * (limit - fpr[last])
    return float(min(1.0, max(0.0, area / limit)))
