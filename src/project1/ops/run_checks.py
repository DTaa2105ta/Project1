"""Run-recipe and training checks used by the jobs (moved verbatim from
``analysis.smoke_test`` and ``analysis.baseline_report``, Refs #38)."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence


def smoke_resolution(resolutions: Sequence[int]) -> int:
    """The smoke-test resolution: the smallest entry of the frozen ``resolutions`` list.

    Raises ``ValueError`` for an empty list. The value is never typed in code: it is read from the
    loaded frozen config by the caller.
    """
    if not resolutions:
        raise ValueError("the frozen config lists no resolution")
    return int(min(resolutions))


def summarize_seconds(values: Sequence[float], skip: int = 0) -> dict[str, float | int]:
    """Mean/median/p90/min/max of ``values[skip:]`` (the first ``skip`` are warm-up).

    p90 is the nearest-rank value: the ``ceil(0.9 * n)``-th smallest. Raises ``ValueError`` when
    nothing is left after skipping.
    """
    kept = sorted(float(v) for v in values[skip:])
    if not kept:
        raise ValueError(f"no values left after skipping {skip} of {len(values)}")
    n = len(kept)
    return {
        "n": n,
        "mean": statistics.fmean(kept),
        "median": statistics.median(kept),
        "p90": kept[math.ceil(0.9 * n) - 1],
        "min": kept[0],
        "max": kept[-1],
    }


def check_fraction_count(n_steps: int, fraction: float) -> int:
    """Number of steps in the first/last window: ``max(1, int(n_steps * fraction))``."""
    return max(1, int(n_steps * fraction))


def loss_medians(losses: Sequence[float], fraction: float) -> tuple[float, float, int]:
    """``(median of the first window, median of the last window, window size)``.

    The window is ``check_fraction_count(len(losses), fraction)`` steps (``int`` rounds down, at
    least 1). Raises ``ValueError`` for an empty list. The median of an even window is the mean of
    its two middle values (``statistics.median``).
    """
    if not losses:
        raise ValueError("no losses")
    n = check_fraction_count(len(losses), fraction)
    return statistics.median(losses[:n]), statistics.median(losses[-n:]), n


def loss_decreased(losses: Sequence[float], fraction: float) -> bool:
    """True iff the median of the last window is **lower** than the median of the first window.

    Equal medians (a flat loss) count as "did not decrease".
    """
    first, last, _ = loss_medians(losses, fraction)
    return last < first
