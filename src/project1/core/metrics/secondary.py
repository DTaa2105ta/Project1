"""Secondary metrics: P-AP and recall by defect size (task #11).

**P-AP and recall by defect size are secondary, diagnostic metrics. They are reported only and
are never used to select a configuration** (plan section 8; the co-primary metrics are I-AUROC,
AU-PRO@0.05, AU-PRO@0.30 and FNR@FPR).

Inputs: ``N`` anomaly maps and ``N`` binary masks of shape ``(N, H, W)``; a higher score is more
anomalous and mask value 1 is defect. ``H`` and ``W`` are free, so one function serves every
resolution. Good images (empty masks) belong in the stack. Nothing here reads the config: the
caller passes the pixel FPR targets (``recall_by_size.pixel_fpr_targets``), and passes maps and
masks on the same grid. In round 0 that is the evaluation grid ``contracts.maps.MAP_GRID`` (256,
plan section 14, 2026-11-25): native masks resized with ``project1.data.resize_mask(mask,
MAP_GRID)``, and ``patch_size = data.PATCH * MAP_GRID / resolutions[0]`` (392 px patch units at
every resolution), computed by the caller (``project1.score_cell``). Results do not depend on
image order.

P-AP
    Average precision over all pixels of all images pooled (good images included), not a mean of
    per-image values. It is ``sklearn.metrics.average_precision_score`` on the flattened arrays:
    the step-wise sum over distinct score thresholds, with tied scores treated as one threshold.

Recall by defect size
    A **region** is a connected component of a mask (8-connected, :func:`label_regions`). Its
    **size** is its pixel area divided by ``patch_size ** 2`` (the area is measured on the arrays
    passed in). Sizes are grouped by ``bin_edges``: with edges ``(e0, e1, ..., ek)`` the groups
    are ``[0, e0)``, ``[e0, e1)``, ..., ``[ek, inf)``. The **lower edge is inclusive**: a region
    of exactly ``e0`` patches falls in the group that starts at ``e0``. A region is **detected**
    iff the maximum anomaly score inside it is ``>= threshold`` (plan section 8; owner decision of
    2026-11-23), so one hot pixel is enough and a score equal to the threshold counts. The recall
    of a group is ``n_detected / n_regions``, or ``nan`` (with ``n_regions == 0``) for a group with
    no region.

Pixel threshold
    :func:`pixel_threshold_at_fpr` uses the convention of
    :func:`project1.metrics.operating_point.threshold_at_fpr` on all pixels of good images
    (``score >= threshold`` is flagged; the largest achievable FPR not above the target; tied
    scores flip together). This is a **pixel-level** FPR, not the image-level FPR of O7.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score

from project1.core.metrics.operating_point import OperatingPoint, threshold_at_fpr
from project1.core.metrics.regions import label_regions
from project1.core.validation import check_maps_and_masks, check_positive_rate

PATCH_SIZE = 14
"""Side of one ViT patch in pixels of the model input (plan sections 4.3 and 8); the default of
``patch_size``, right only for arrays at the model input resolution. On the 256 evaluation grid
the caller passes ``data.PATCH * MAP_GRID / resolutions[0]`` instead (module docstring)."""

SIZE_BIN_EDGES = (1, 2, 4)
"""Group edges in patches: groups ``<1``, ``1-2``, ``2-4``, ``>=4``, lower edge inclusive. [A]"""


@dataclass(frozen=True)
class SizeGroup:
    """Regions whose size in patches lies in ``[low, high)``.

    ``high`` is ``inf`` for the last group. ``recall`` is ``n_detected / n_regions`` and is
    ``nan`` when ``n_regions == 0``.
    """

    low: float
    high: float
    n_regions: int
    n_detected: int
    recall: float


@dataclass(frozen=True)
class RecallBySize:
    """Recall by defect size at one pixel threshold: one :class:`SizeGroup` per group."""

    groups: tuple[SizeGroup, ...]


@dataclass(frozen=True)
class RecallAtTarget:
    """Recall by size at the pixel threshold built for one pixel FPR target.

    ``pixel_fpr`` is the achieved pixel FPR on the good images (never above ``pixel_fpr_target``).
    """

    pixel_fpr_target: float
    pixel_fpr: float
    threshold: float
    recall_by_size: RecallBySize


def p_ap(anomaly_maps: object, masks: object) -> float:
    """Pooled pixel average precision, a float in [0, 1] (definition in the module docstring).

    Raises ``ValueError`` for a shape mismatch or an empty stack, NaN/inf in a map, a mask value
    other than 0 and 1, or masks with no defect pixel at all (no positive to rank).
    """
    maps, bin_masks = check_maps_and_masks(anomaly_maps, masks)
    if not bin_masks.any():
        raise ValueError("masks contain no defect pixel: P-AP has no positive pixel")
    return float(average_precision_score(bin_masks.ravel(), maps.ravel()))


def pixel_threshold_at_fpr(anomaly_maps: object, masks: object, fpr: float) -> float:
    """Pixel score threshold whose **pixel-level** FPR on these good images is just below ``fpr``.

    This is the fraction of good *pixels* flagged, not the fraction of good *images* flagged (the
    image-level FPR of O7). ``anomaly_maps`` and ``masks`` are ``(N, H, W)``; only good images are
    accepted, so every mask pixel must be 0. The threshold comes from
    :func:`project1.metrics.operating_point.threshold_at_fpr` applied to all pixels of the stack:
    ``score >= threshold`` is flagged and the achieved FPR is the largest achievable one not above
    ``fpr``.

    Raises ``ValueError`` for invalid maps or masks, ``fpr`` outside (0, 1), or any mask pixel
    equal to 1.
    """
    rate = _check_open_rate(fpr, "fpr")
    maps, bin_masks = check_maps_and_masks(anomaly_maps, masks)
    return _good_pixel_operating_point(maps, bin_masks, rate).threshold


def recall_by_size(
    anomaly_maps: object,
    masks: object,
    threshold: float,
    patch_size: float = PATCH_SIZE,
    bin_edges: Sequence[float] = SIZE_BIN_EDGES,
) -> RecallBySize:
    """Recall of defect regions by size at a pixel ``threshold`` (see the module docstring).

    ``patch_size`` is in pixels of the arrays passed in; ``bin_edges`` are sizes in patches,
    strictly increasing and greater than 0. A group with no region has ``recall = nan``.

    Raises ``ValueError`` naming the argument for a shape mismatch, a non-binary mask, NaN/inf in a
    map or in ``threshold``, ``patch_size`` <= 0, or ``bin_edges`` that are empty, not finite, not
    strictly increasing or not greater than 0.
    """
    maps, bin_masks = check_maps_and_masks(anomaly_maps, masks)
    thr = _check_finite_number(threshold, "threshold")
    patch = _check_patch_size(patch_size)
    edges = _check_bin_edges(bin_edges)
    sizes, detected = _region_sizes_and_detection(maps, bin_masks, thr, patch)
    group_of = np.searchsorted(edges, sizes, side="right")  # lower edge inclusive
    n_groups = edges.size + 1
    n_regions = np.bincount(group_of, minlength=n_groups)
    n_detected = np.bincount(group_of[detected], minlength=n_groups)
    lows = [0.0, *edges.tolist()]
    highs = [*edges.tolist(), math.inf]
    return RecallBySize(
        groups=tuple(
            SizeGroup(
                low=lows[i],
                high=highs[i],
                n_regions=int(n_regions[i]),
                n_detected=int(n_detected[i]),
                recall=(int(n_detected[i]) / int(n_regions[i]) if n_regions[i] else float("nan")),
            )
            for i in range(n_groups)
        )
    )


def recall_by_size_at_targets(
    anomaly_maps: object,
    masks: object,
    pixel_fpr_targets: Sequence[float],
    patch_size: float = PATCH_SIZE,
    bin_edges: Sequence[float] = SIZE_BIN_EDGES,
) -> list[RecallAtTarget]:
    """Recall by size at the pixel threshold of every pixel FPR target, from one dev stack.

    The threshold is built from the images whose mask is empty (the good images of the stack)
    with :func:`pixel_threshold_at_fpr` semantics (a pixel-level FPR, not the image-level FPR of
    O7); recall is then measured on all the defect regions of the stack. Returns one
    :class:`RecallAtTarget` per target, in the given order (the first target is the primary one).
    The caller reads ``recall_by_size.pixel_fpr_targets`` from the config; there is no default.

    Raises ``ValueError`` if there is no image with an empty mask, ``pixel_fpr_targets`` is empty
    or holds a value outside (0, 1), plus every error of :func:`recall_by_size`.
    """
    targets = [_check_open_rate(t, "pixel_fpr_targets") for t in _as_sequence(pixel_fpr_targets)]
    if not targets:
        raise ValueError("pixel_fpr_targets must not be empty")
    maps, bin_masks = check_maps_and_masks(anomaly_maps, masks)
    good = ~bin_masks.any(axis=(1, 2))
    if not good.any():
        raise ValueError(
            "masks contain no image with an empty mask: no good image for the threshold"
        )
    results = []
    for target in targets:
        point = _good_pixel_operating_point(maps[good], bin_masks[good], target)
        results.append(
            RecallAtTarget(
                pixel_fpr_target=target,
                pixel_fpr=point.fpr,
                threshold=point.threshold,
                recall_by_size=recall_by_size(
                    maps, bin_masks, point.threshold, patch_size, bin_edges
                ),
            )
        )
    return results


def _good_pixel_operating_point(maps: np.ndarray, masks: np.ndarray, fpr: float) -> OperatingPoint:
    """Threshold and achieved pixel FPR from all pixels of validated good images."""
    if masks.any():
        raise ValueError("masks must be empty (all 0): the pixel threshold uses good images only")
    return threshold_at_fpr(maps.ravel(), fpr)


def _region_sizes_and_detection(
    maps: np.ndarray, masks: np.ndarray, threshold: float, patch_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """Size in patches and detected flag (max score in region >= threshold) of every region."""
    sizes: list[np.ndarray] = []
    detected: list[np.ndarray] = []
    for score_map, mask in zip(maps, masks, strict=True):
        labels, count = label_regions(mask)
        if count == 0:
            continue
        ids = np.arange(1, count + 1)
        areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        peaks = np.asarray(ndimage.maximum(score_map, labels, ids), dtype=np.float64)
        sizes.append(areas / patch_size**2)
        detected.append(peaks >= threshold)
    if not sizes:
        return np.empty(0), np.empty(0, dtype=bool)
    return np.concatenate(sizes), np.concatenate(detected)


def _as_sequence(values: object) -> list[object]:
    """``values`` as a list; ``ValueError`` if it is not a non-string sequence of items."""
    if isinstance(values, str | bytes) or not hasattr(values, "__iter__"):
        raise ValueError(f"pixel_fpr_targets must be a sequence of numbers, got {values!r}")
    return list(values)  # type: ignore[call-overload]


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float | np.integer | np.floating)


def _check_finite_number(value: object, name: str) -> float:
    """``value`` as a finite float; ``ValueError`` naming ``name`` otherwise."""
    if not _is_number(value) or not math.isfinite(float(value)):  # type: ignore[arg-type]
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)  # type: ignore[arg-type]


def _check_open_rate(value: object, name: str) -> float:
    """``value`` as a float in (0, 1), both ends excluded; ``ValueError`` naming ``name``."""
    rate = check_positive_rate(value, name)
    if rate >= 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {rate}")
    return rate


def _check_patch_size(value: object) -> float:
    patch = _check_finite_number(value, "patch_size")
    if patch <= 0:
        raise ValueError(f"patch_size must be > 0, got {patch}")
    return patch


def _check_bin_edges(value: object) -> np.ndarray:
    """``bin_edges`` as a 1-D float array: non-empty, finite, > 0, strictly increasing."""
    try:
        edges = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bin_edges must be a sequence of numbers: {exc}") from exc
    if edges.ndim != 1 or edges.size == 0:
        raise ValueError(f"bin_edges must be a non-empty 1-D sequence, got shape {edges.shape}")
    if not np.isfinite(edges).all():
        raise ValueError("bin_edges must be finite (found NaN or inf)")
    if edges[0] <= 0:
        raise ValueError(f"bin_edges must be greater than 0, got {edges.tolist()}")
    if (np.diff(edges) <= 0).any():
        raise ValueError(f"bin_edges must be strictly increasing, got {edges.tolist()}")
    return edges
