"""Input checks shared by every metric: raise ``ValueError`` naming the parameter (task #9).

Conventions (``_docs/architecture.md``, "Defined once"): a score array is 1-D, finite, and
higher means more anomalous; a label array is 1-D with ``1`` = defective and ``0`` = good.
Nothing here reads a file or the config.
"""

from __future__ import annotations

import numpy as np


def as_score_array(scores: object, name: str = "scores") -> np.ndarray:
    """Return ``scores`` as a non-empty, 1-D, finite ``float64`` array.

    Raises ``ValueError`` (naming ``name``) for non-numeric input, a shape other than 1-D, an
    empty array, or any NaN / +-inf.
    """
    try:
        arr = np.asarray(scores, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {type(scores).__name__}: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite (found NaN or inf)")
    return arr


def as_label_array(labels: object, name: str = "labels") -> np.ndarray:
    """Return ``labels`` as a non-empty 1-D ``int64`` array of 0 (good) and 1 (defective).

    Booleans are accepted (``True`` = 1). Raises ``ValueError`` naming ``name`` for any other
    value, a non-1-D shape or an empty array.
    """
    try:
        arr = np.asarray(labels)
        numeric = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric 0/1, got {type(labels).__name__}: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all((numeric == 0) | (numeric == 1)):
        raise ValueError(f"{name} must contain only 0 (good) and 1 (defective)")
    return numeric.astype(np.int64)


def check_scores_labels(
    scores: object,
    labels: object,
    scores_name: str = "scores",
    labels_name: str = "labels",
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a score array with its label array; return ``(float64 scores, int64 labels)``.

    On top of :func:`as_score_array` and :func:`as_label_array`: both arrays have the same
    length, and both classes (0 and 1) are present. A one-class sample has no AUROC and no
    FNR, so it is rejected here rather than returning a number.
    """
    s = as_score_array(scores, scores_name)
    y = as_label_array(labels, labels_name)
    if s.shape != y.shape:
        raise ValueError(
            f"{scores_name} and {labels_name} must have the same length, "
            f"got {s.shape[0]} and {y.shape[0]}"
        )
    n_defective = int(y.sum())
    if n_defective == 0 or n_defective == y.size:
        present = "defective (1)" if n_defective else "good (0)"
        raise ValueError(f"{labels_name} must contain both classes, only {present} is present")
    return s, y


def check_rate(value: object, name: str) -> float:
    """Return ``value`` as a float in [0, 1]; ``ValueError`` naming ``name`` otherwise.

    NaN, booleans and non-numbers are rejected.
    """
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}")
    rate = float(value)
    if not 0.0 <= rate <= 1.0:  # False for NaN too
        raise ValueError(f"{name} must be in [0, 1], got {rate}")
    return rate


def check_positive_rate(value: object, name: str) -> float:
    """Return ``value`` as a float in (0, 1]; ``ValueError`` naming ``name`` otherwise.

    Used for limits where 0 is meaningless (an AU-PRO FPR limit). NaN, booleans and non-numbers
    are rejected.
    """
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{name} must be a number in (0, 1], got {value!r}")
    rate = float(value)
    if not 0.0 < rate <= 1.0:  # False for NaN too
        raise ValueError(f"{name} must be in (0, 1], got {rate}")
    return rate


def check_maps_and_masks(
    anomaly_maps: object,
    masks: object,
    maps_name: str = "anomaly_maps",
    masks_name: str = "masks",
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a stack of anomaly maps with its stack of masks; return ``(maps, bool masks)``.

    Both are ``(N, H, W)`` with the same shape, ``N, H, W >= 1``; ``H`` and ``W`` are free (the
    stack works at any resolution). Maps are numeric and finite (higher = more anomalous); their
    dtype is kept (a float below 32 bits is widened to float32) so a large stack is not copied
    to float64. Masks hold only 0 and 1 (booleans accepted); ``True`` = defect. Whether the masks
    contain a defect pixel is not checked here: that depends on the metric.

    Raises ``ValueError`` naming the argument for non-numeric input, a shape other than 3-D,
    mismatched shapes, an empty stack, NaN/inf in a map, or a mask value other than 0 and 1.
    """
    maps = _as_numeric_stack(anomaly_maps, maps_name)
    if maps.dtype.kind == "f":
        if maps.dtype.itemsize < 4:
            maps = maps.astype(np.float32)
        if not np.isfinite(maps).all():
            raise ValueError(f"{maps_name} must be finite (found NaN or inf)")
    raw = _as_numeric_stack(masks, masks_name, allow_bool=True)
    if raw.shape != maps.shape:
        raise ValueError(
            f"{maps_name} and {masks_name} must have the same shape, "
            f"got {maps.shape} and {raw.shape}"
        )
    if raw.dtype.kind == "b":
        return maps, raw
    binary = raw == 1
    if not (binary | (raw == 0)).all():  # also False for NaN
        raise ValueError(f"{masks_name} must contain only 0 (background) and 1 (defect)")
    return maps, binary


def _as_numeric_stack(values: object, name: str, allow_bool: bool = False) -> np.ndarray:
    """Return ``values`` as a non-empty 3-D numeric array, or raise ``ValueError``."""
    try:
        arr = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array, got {type(values).__name__}") from exc
    kinds = "biuf" if allow_bool else "iuf"
    if arr.dtype.kind not in kinds:
        raise ValueError(f"{name} must be numeric (dtype {arr.dtype} is not)")
    if arr.ndim != 3:
        raise ValueError(f"{name} must be a 3-D array (N, H, W), got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty, got shape {arr.shape}")
    return arr
