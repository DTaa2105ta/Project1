"""Connected defect regions of a binary mask, with one connectivity for every metric (task #10).

A *region* is a connected component of the foreground (value 1) of a mask. The connectivity is
**8** (a pixel touches its four edge neighbours and its four diagonal neighbours). This matches
the public AU-PRO reference code, whose ``scipy.ndimage.label`` call uses the structuring element
``numpy.ones((3, 3))`` (Dinomaly2 ``adeval/au_pro.py``, commit
``d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17``; see ``tests/metrics/test_aupro.py``). AU-PRO (#10)
and recall by defect size (#11) both read regions from here, so they agree on what one defect is.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

CONNECTIVITY = 8
"""Neighbourhood used to join pixels into one region (8 = edges and diagonals)."""

_STRUCTURE = np.ones((3, 3), dtype=np.int8)


def label_regions(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label the regions of one 2-D binary mask.

    ``mask`` is a 2-D array whose non-zero entries are foreground (the caller validates values
    with :func:`project1.validation.check_maps_and_masks`). Returns ``(labels, count)``: ``labels``
    has the shape of ``mask``, 0 for background and ``1..count`` for the regions;
    ``count`` is the number of regions (0 for an empty mask). Region sizes are
    ``numpy.bincount(labels.ravel())[1:]``.

    Raises ``ValueError`` if ``mask`` is not 2-D.
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be a 2-D array, got shape {arr.shape}")
    labels, count = ndimage.label(arr != 0, structure=_STRUCTURE)
    return labels, int(count)
