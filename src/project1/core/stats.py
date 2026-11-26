"""Bootstrap confidence intervals and paired differences with stratified resampling (task #12).

Images are resampled with replacement **inside each stratum** (good / defective), so every
replicate keeps the original number of good and of defective images. Pooled 3-class numbers are
the meaningful ones, so the class is not a stratum (plan 7.2, ``CLAUDE.md``); per-class intervals
are descriptive and come from calling these functions on a per-class subset.

Conventions
-----------
* Percentile interval: ``numpy.percentile(values, q, method=QUANTILE_METHOD)`` at
  ``q = 100 * (1 - confidence_level) / 2`` (lower) and ``q = 100 * (1 + confidence_level) / 2``
  (upper), over the replicates whose value is finite.
* ``estimate`` is the metric on the original, unresampled data, not the bootstrap mean.
* "Excludes 0" means 0 is strictly outside ``[lower, upper]`` (see
  :attr:`BootstrapCI.excludes_zero`).
* A replicate whose metric value is not finite (NaN or +-inf) is *undefined*: it is counted in
  ``n_undefined`` and left out of the percentiles. A ``RuntimeWarning`` is issued when the
  undefined fraction exceeds ``MAX_UNDEFINED_FRACTION``, and ``ValueError`` when every replicate
  is undefined. A ``ValueError`` raised by ``metric_fn`` itself is never caught.
* ``scipy.stats.bootstrap`` is not used: it has no option to resample inside strata.
* The seed is a required argument, logged by the caller per run. It is never ``split.seed`` and
  nothing here reads the config.

Calling convention
------------------
``data`` is one numpy array, or a tuple of numpy arrays, whose first axis indexes the images.
``metric_fn(data_sel, labels_sel)`` receives the same structure indexed by the resampled rows
(a tuple stays a tuple) plus the resampled labels, and returns a float. Examples::

    from project1.core.metrics import au_pro, i_auroc

    # image-level metric: data = the image scores
    bootstrap_ci(i_auroc, scores, labels, seed=0)

    # pixel-level metric: data = (anomaly_maps, masks)
    bootstrap_ci(lambda d, y: au_pro(d[0], d[1], fpr_limit), (maps, masks), labels, seed=0)
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from project1.core.validation import as_label_array

# [A] Assumption, not in the plan: callers log the value they pass (see #22).
DEFAULT_N_REPLICATES = 2000
# Plan 9.1 and CLAUDE.md (Statistics): 95% intervals.
CONFIDENCE_LEVEL = 0.95
# [A] The numpy default.
QUANTILE_METHOD = "linear"
# [A] One image in a stratum cannot be resampled into anything but itself.
MIN_STRATUM_SIZE = 2
# Owner decision (2026-11-25). A warning threshold only; never used for selection.
MAX_UNDEFINED_FRACTION = 0.10

_STRATUM_NAMES = {0: "good (0)", 1: "defective (1)"}

Data = np.ndarray | tuple[np.ndarray, ...]
MetricFn = Callable[[object, np.ndarray], float]


@dataclass(frozen=True)
class BootstrapCI:
    """A metric value with its percentile bootstrap interval and how it was computed."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    n_replicates: int
    n_undefined: int
    seed: int

    @property
    def excludes_zero(self) -> bool:
        """True iff 0 lies strictly outside ``[lower, upper]``: ``lower > 0`` or ``upper < 0``."""
        return self.lower > 0 or self.upper < 0


@dataclass(frozen=True)
class PairedBootstrapDiff:
    """Configurations A and B on the same images, and the interval of ``metric(A) - metric(B)``."""

    a: BootstrapCI
    b: BootstrapCI
    diff: BootstrapCI


def stratified_resample_indices(labels: object, n_replicates: int, seed: int) -> np.ndarray:
    """Return an ``int64`` array ``(n_replicates, N)`` of image indices resampled by stratum.

    Row ``r`` holds indices into the ``N`` images, drawn with replacement inside each stratum
    (label 0 = good, label 1 = defective), so every row holds exactly as many good-labelled and
    as many defective-labelled indices as ``labels`` does. Draw rule: one
    ``numpy.random.default_rng(seed)``; the good stratum first, then the defective one; for a
    stratum of ``n`` images, ``rng.integers(0, n, size=(n_replicates, n))`` is mapped to the
    stratum's image indices (in increasing order). The first ``n_good`` columns of a row come
    from the good stratum and the remaining columns from the defective one. Metrics must not
    depend on the order of the images.

    Raises ``ValueError`` naming the argument for labels outside {0, 1}, a stratum with fewer
    than ``MIN_STRATUM_SIZE`` images, ``n_replicates`` below 1, or a ``seed`` that is not an
    integer.
    """
    y = as_label_array(labels)
    _check_n_replicates(n_replicates)
    _check_seed(seed)
    strata = [np.flatnonzero(y == value) for value in (0, 1)]
    for value, idx in enumerate(strata):
        if idx.size < MIN_STRATUM_SIZE:
            raise ValueError(
                f"labels: the {_STRATUM_NAMES[value]} stratum has {idx.size} image(s), "
                f"at least {MIN_STRATUM_SIZE} are needed to resample"
            )
    rng = np.random.default_rng(seed)
    blocks = [idx[rng.integers(0, idx.size, size=(n_replicates, idx.size))] for idx in strata]
    return np.concatenate(blocks, axis=1).astype(np.int64, copy=False)


def bootstrap_ci(
    metric_fn: MetricFn,
    data: Data,
    labels: object,
    *,
    n_replicates: int = DEFAULT_N_REPLICATES,
    confidence_level: float = CONFIDENCE_LEVEL,
    seed: int,
) -> BootstrapCI:
    """Percentile bootstrap interval of ``metric_fn`` over stratified resamples of the images.

    ``metric_fn(data_sel, labels_sel)`` is called once on the original data (``estimate``) and
    once per replicate, in row order of :func:`stratified_resample_indices`. Conventions and the
    calling convention are in the module docstring.

    Raises ``ValueError`` naming the argument for invalid input (see
    :func:`stratified_resample_indices`), an array in ``data`` whose length differs from
    ``labels``, or ``confidence_level`` outside (0, 1); and when every replicate is undefined.
    """
    y = as_label_array(labels)
    _check_confidence_level(confidence_level)
    data = _as_data("data", data, y.shape[0])
    rows = stratified_resample_indices(y, n_replicates, seed)
    estimate = _evaluate(metric_fn, data, y)
    values = np.array([_evaluate(metric_fn, data, y, row) for row in rows])
    return _summarise(estimate, values, n_replicates, confidence_level, seed, "data")


def paired_bootstrap_diff(
    metric_fn: MetricFn,
    data_a: Data,
    data_b: Data,
    labels: object,
    *,
    n_replicates: int = DEFAULT_N_REPLICATES,
    confidence_level: float = CONFIDENCE_LEVEL,
    seed: int,
) -> PairedBootstrapDiff:
    """Bootstrap interval of ``metric(A) - metric(B)`` for two configurations on the same images.

    Every replicate uses the same row of :func:`stratified_resample_indices` for A and for B, so
    the comparison is paired. ``a`` and ``b`` are the intervals of each configuration alone;
    ``diff.n_undefined`` counts the replicates where A or B is undefined (those replicates are
    left out of the ``diff`` percentiles). Call order per replicate: A, then B.

    Raises ``ValueError`` as :func:`bootstrap_ci` does, naming ``data_a`` or ``data_b`` for a
    length mismatch.
    """
    y = as_label_array(labels)
    _check_confidence_level(confidence_level)
    data_a = _as_data("data_a", data_a, y.shape[0])
    data_b = _as_data("data_b", data_b, y.shape[0])
    rows = stratified_resample_indices(y, n_replicates, seed)
    est_a = _evaluate(metric_fn, data_a, y)
    est_b = _evaluate(metric_fn, data_b, y)
    vals_a = np.empty(n_replicates)
    vals_b = np.empty(n_replicates)
    for r, row in enumerate(rows):
        vals_a[r] = _evaluate(metric_fn, data_a, y, row)
        vals_b[r] = _evaluate(metric_fn, data_b, y, row)
    args = (n_replicates, confidence_level, seed)
    return PairedBootstrapDiff(
        a=_summarise(est_a, vals_a, *args, "data_a"),
        b=_summarise(est_b, vals_b, *args, "data_b"),
        diff=_summarise(est_a - est_b, vals_a - vals_b, *args, "the difference"),
    )


def _check_n_replicates(n_replicates: object) -> None:
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int | np.integer):
        raise ValueError(f"n_replicates must be an integer, got {n_replicates!r}")
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be at least 1, got {n_replicates}")


def _check_seed(seed: object) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise ValueError(f"seed must be an integer, got {seed!r}")


def _check_confidence_level(confidence_level: object) -> None:
    ok = isinstance(confidence_level, int | float | np.integer | np.floating)
    if isinstance(confidence_level, bool) or not ok or not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be a number in (0, 1), got {confidence_level!r}")


def _as_data(name: str, data: Data, n_images: int) -> Data:
    """Return ``data`` as an array or tuple of arrays whose first axis has ``n_images`` rows."""
    is_tuple = isinstance(data, tuple)
    arrays = tuple(np.asarray(a) for a in data) if is_tuple else (np.asarray(data),)
    for arr in arrays:
        if arr.ndim == 0 or arr.shape[0] != n_images:
            raise ValueError(
                f"{name} must have the same length as labels on its first axis, "
                f"got shape {arr.shape} and {n_images} labels"
            )
    return arrays if is_tuple else arrays[0]


def _evaluate(
    metric_fn: MetricFn, data: Data, labels: np.ndarray, rows: np.ndarray | None = None
) -> float:
    """Apply ``metric_fn`` to the images in ``rows`` (all images when ``rows`` is None)."""
    if rows is None:
        return float(metric_fn(data, labels))
    sel = tuple(a[rows] for a in data) if isinstance(data, tuple) else data[rows]
    return float(metric_fn(sel, labels[rows]))


def _summarise(
    estimate: float,
    values: np.ndarray,
    n_replicates: int,
    confidence_level: float,
    seed: int,
    what: str,
) -> BootstrapCI:
    """Percentile interval of the finite ``values``; count, warn about or reject undefined ones."""
    finite = np.isfinite(values)
    n_undefined = int(values.size - finite.sum())
    if n_undefined == values.size:
        raise ValueError(f"every bootstrap replicate of {what} is undefined (not finite)")
    if n_undefined / n_replicates > MAX_UNDEFINED_FRACTION:
        warnings.warn(
            f"{n_undefined} of {n_replicates} bootstrap replicates of {what} are undefined "
            f"(not finite), above the {MAX_UNDEFINED_FRACTION} warning threshold",
            RuntimeWarning,
            stacklevel=3,
        )
    lower_q = 100 * (1 - confidence_level) / 2
    upper_q = 100 * (1 + confidence_level) / 2
    lower, upper = np.percentile(values[finite], [lower_q, upper_q], method=QUANTILE_METHOD)
    return BootstrapCI(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        confidence_level=confidence_level,
        n_replicates=n_replicates,
        n_undefined=n_undefined,
        seed=seed,
    )
