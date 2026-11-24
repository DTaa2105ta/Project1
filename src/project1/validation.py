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
