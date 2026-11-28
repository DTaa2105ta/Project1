"""K2b phase B: offline post-processing sweep on per-group token-grid maps (CPU, numpy only).

Inputs: ``group_maps.npy`` of one inference attempt (``modal_jobs/infer_groups.py``; float32
``(n, 3, s, s)``: S1, S2, combined at the token grid), the dev masks, and the phase A geometry
table (``project1.analysis.defect_geometry``). Every metric comes from ``core.metrics`` (and the
image scores from ``pipeline.inference.scores_for``); nothing is re-implemented here except the
map post-processing, which is the object of the sweep.

Map path (``_docs/kaizen/k2b.md`` section 2 and Amendment 1)
-----------------------------------------------------------
1. Each group map is resized from the token grid to the model input size ``R`` with bilinear
   interpolation, ``align_corners=True`` (upstream ``cal_anomaly_maps``).
2. Fusion: ``mean`` (S1+S2)/2, ``S1``, ``S2`` or ``max`` (pixel-wise maximum at size ``R``).
3. Bilinear resize to the 256 grid, ``align_corners=False`` (torch semantics: source coordinate
   ``(dst + 0.5) * in / out - 0.5`` clamped below at 0).
4. Blur. Sweep cells: Gaussian with ``sigma_grid = sigma_patch * 14 * 256 / R``, separable,
   normalised, radius ``ceil(3 * sigma_grid)``, reflect padding (``scipy`` mode ``mirror``, i.e.
   torch ``reflect``: the edge pixel is not repeated); ``sigma_patch = 0`` means no blur. Reference
   row ``K1 default``: mean fusion and the exact upstream kernel ``get_gaussian_kernel(5, 4)`` with
   zero padding (Amendment 1 (b)).
5. Image scores: ``scores_for`` (the frozen aggregation rules).

Regions and denominators
------------------------
Pixel metrics use the 256-grid masks of ``pipeline.score_cell.dev_masks`` (623 regions). Every
region is in every recall: a region whose peak score is below the threshold (whatever the reason)
is a miss. Region attributes (type, width) come from the native region with the largest overlap
(each grid pixel covers a 4 x 4 native block); a grid region whose native overlaps have more than
one type is ``other`` [A]. Pixel thresholds are recomputed per configuration from the dev good
images (``pixel_threshold_at_fpr``), at every ``recall_by_size.pixel_fpr_targets`` value.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from project1.core.data import PATCH
from project1.core.metrics.regions import label_regions

FUSIONS = ("mean", "max", "S1", "S2")  # also the final tie-break order of the freeze rule
SIGMAS_PATCH = (0.0, 0.25, 0.5, 1.0)
GRID = 256
UPSTREAM_KERNEL, UPSTREAM_SIGMA = 5, 4
TYPE_DISC, TYPE_SCRATCH, TYPE_OTHER = "stamped disc", "scratch-like", "other"
REGION_TYPES = (TYPE_DISC, TYPE_SCRATCH, TYPE_OTHER)
DISC_AREA, DISC_BOX = 97, [11, 11]
HALF_PATCH_644_PX = 0.5 * PATCH * 1024 / 644  # 11.13 native px: half a K1 (644 px) patch
SCRATCH_ELONGATION, SCRATCH_WIDTH_PX = 4.0, HALF_PATCH_644_PX  # phase A rule
WIDTH_BUCKETS = ("[0,4)", "[4,8)", "[8,16)", "[16,32)", "[32,64)", "[64,inf)")


# ------------------------------------------------------------------------------------------------
# interpolation and blur (torch semantics, float64 inside)
# ------------------------------------------------------------------------------------------------


def bilinear_matrix(n_in: int, n_out: int, align_corners: bool) -> np.ndarray:
    """``(n_out, n_in)`` weights of 1-D linear interpolation as ``torch.nn.functional.interpolate``.

    ``align_corners=True``: ``src = dst * (n_in - 1) / (n_out - 1)``. ``False``: ``src = (dst +
    0.5) * n_in / n_out - 0.5`` clamped below at 0. Then ``i0 = floor(src)``, ``i1 = min(i0 + 1,
    n_in - 1)``, weights ``1 - l`` and ``l`` with ``l = src - i0``.
    """
    dst = np.arange(n_out, dtype=np.float64)
    if align_corners:
        src = dst * ((n_in - 1) / (n_out - 1)) if n_out > 1 else np.zeros(1)
    else:
        src = np.maximum((dst + 0.5) * (n_in / n_out) - 0.5, 0.0)
    i0 = np.minimum(np.floor(src).astype(int), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    lam = src - i0
    w = np.zeros((n_out, n_in))
    np.add.at(w, (np.arange(n_out), i0), 1.0 - lam)
    np.add.at(w, (np.arange(n_out), i1), lam)
    return w


def resize(img: np.ndarray, n_out: int, align_corners: bool) -> np.ndarray:
    """Bilinear resize of a square 2-D (or stacked ``(..., n, n)``) array to ``n_out``."""
    w = bilinear_matrix(img.shape[-1], n_out, align_corners)
    return w @ img @ w.T


def upstream_kernel(
    kernel_size: int = UPSTREAM_KERNEL, sigma: float = UPSTREAM_SIGMA
) -> np.ndarray:
    """numpy copy of upstream ``utils.get_gaussian_kernel`` (2-D, normalised to sum 1)."""
    c = np.arange(kernel_size, dtype=np.float64)
    xx, yy = np.meshgrid(c, c)
    m = (kernel_size - 1) / 2.0
    k = np.exp(-((xx - m) ** 2 + (yy - m) ** 2) / (2.0 * sigma**2)) / (2.0 * math.pi * sigma**2)
    return k / k.sum()


def blur_upstream(img: np.ndarray) -> np.ndarray:
    """The upstream 5 x 5 sigma-4 blur with zero padding (``Conv2d(padding=2)``)."""
    return ndimage.correlate(img, upstream_kernel(), mode="constant", cval=0.0)


def gaussian_1d(sigma: float) -> np.ndarray:
    radius = math.ceil(3.0 * sigma)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2.0 * sigma**2))
    return k / k.sum()


def blur_sweep(img: np.ndarray, sigma_grid: float) -> np.ndarray:
    """Separable normalised Gaussian, radius ``ceil(3 sigma)``, reflect padding; 0 = identity."""
    if sigma_grid == 0:
        return img.copy()
    k = gaussian_1d(sigma_grid)
    if k.size // 2 >= img.shape[-1]:
        raise ValueError(f"kernel radius {k.size // 2} too large for reflect padding")
    out = ndimage.correlate1d(img, k, axis=-1, mode="mirror")
    return ndimage.correlate1d(out, k, axis=-2, mode="mirror")


def sigma_grid(sigma_patch: float, resolution: int) -> float:
    """Sigma in 256-grid pixels for a sigma in patches at model input size ``resolution``."""
    return sigma_patch * PATCH * GRID / resolution


def fused_grid_maps(group_maps: np.ndarray, resolution: int, fusion: str) -> np.ndarray:
    """Steps 1-3: token grid -> input size (align_corners) -> fusion -> 256 grid. float64."""
    w_up = bilinear_matrix(group_maps.shape[-1], resolution, True)
    w_down = bilinear_matrix(resolution, GRID, False)
    out = np.empty((group_maps.shape[0], GRID, GRID))
    for i, g in enumerate(group_maps.astype(np.float64)):
        if fusion in ("mean", "S1", "S2"):  # linear: compose the two resizes
            src = {"mean": (g[0] + g[1]) / 2.0, "S1": g[0], "S2": g[1]}[fusion]
            w = w_down @ w_up
            out[i] = w @ src @ w.T
        elif fusion == "max":
            big = np.maximum(w_up @ g[0] @ w_up.T, w_up @ g[1] @ w_up.T)
            out[i] = w_down @ big @ w_down.T
        else:
            raise ValueError(f"unknown fusion {fusion!r}")
    return out


def postprocess(
    group_maps: np.ndarray, resolution: int, fusion: str, sigma_patch: float | None
) -> np.ndarray:
    """Full map path; ``sigma_patch=None`` is the K1 default reference (upstream kernel)."""
    fused = fused_grid_maps(group_maps, resolution, fusion)
    if sigma_patch is None:
        blurred = np.stack([blur_upstream(m) for m in fused])
    else:
        s = sigma_grid(sigma_patch, resolution)
        blurred = np.stack([blur_sweep(m, s) for m in fused])
    return blurred.astype(np.float32)


def dof(fusion: str, sigma_patch: float) -> int:
    """Degrees of freedom of a sweep cell for the freeze rule's tie-break."""
    return int(fusion != "mean") + int(sigma_patch != 0)


def choose(cells: Sequence[dict]) -> dict:
    """The freeze rule of k2b.md section 2 over ``cells`` with keys fusion, sigma, aupro_005.

    Best AU-PRO@0.05 rounded to 4 decimals; ties by fewer ``dof``, then smaller sigma, then the
    fusion order of ``FUSIONS``.
    """
    return min(
        cells,
        key=lambda c: (
            -round(c["aupro_005"], 4),
            dof(c["fusion"], c["sigma"]),
            c["sigma"],
            FUSIONS.index(c["fusion"]),
        ),
    )


# ------------------------------------------------------------------------------------------------
# regions: attributes from the phase A table, peaks per configuration
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GridRegion:
    image: int  # position in the map stack
    label: int  # label in label_regions of the 256-grid mask
    region_type: str
    width: float  # native px, from the largest-overlap native region
    n_native: int  # native regions overlapping
    size_bin: str = ""  # phase C: recall-by-size group ("<1", "1-2", "2-4", ">=4"); "" = not used


def width_bucket(width: float) -> str:
    for label, hi in zip(WIDTH_BUCKETS, (4, 8, 16, 32, 64, math.inf), strict=True):
        if width < hi:
            return label
    raise AssertionError


def native_type(row: dict) -> str:
    if row["area"] == DISC_AREA and list(row["bbox_hw"]) == DISC_BOX:
        return TYPE_DISC
    if row["elongation"] >= SCRATCH_ELONGATION and row["width"] < SCRATCH_WIDTH_PX:
        return TYPE_SCRATCH
    return TYPE_OTHER


def grid_regions_for_image(
    image: int, grid_mask: np.ndarray, native_labels: np.ndarray, native_rows: Sequence[dict]
) -> list[GridRegion]:
    """Attributes of every region of one 256-grid mask, in ``label_regions`` order.

    ``native_rows[j]`` belongs to native label ``j + 1``. Overlap: grid pixel ``(r, c)`` covers the
    native block ``[f*r, f*(r+1)) x [f*c, f*(c+1))`` with ``f = native / 256``. A grid region with
    no overlapping native pixel takes the native region nearest to its centre of mass.
    """
    labels, count = label_regions(grid_mask)
    f = native_labels.shape[0] // grid_mask.shape[0]
    blocks = native_labels.reshape(grid_mask.shape[0], f, grid_mask.shape[1], f)
    out = []
    for k in range(1, count + 1):
        rr, cc = np.nonzero(labels == k)
        hit = blocks[rr, :, cc, :].ravel()
        hit = hit[hit > 0]
        if hit.size:
            ids, counts = np.unique(hit, return_counts=True)
            best = int(ids[np.argmax(counts)])
            touched = [int(i) for i in ids]
        else:
            cy, cx = (rr.mean() + 0.5) * f, (cc.mean() + 0.5) * f
            ys, xs = np.nonzero(native_labels)
            j = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
            best = int(native_labels[ys[j], xs[j]])
            touched = [best]
        types = {native_type(native_rows[t - 1]) for t in touched}
        rtype = types.pop() if len(types) == 1 else TYPE_OTHER
        out.append(GridRegion(image, k, rtype, float(native_rows[best - 1]["width"]), len(touched)))
    return out


def region_peaks(maps: np.ndarray, masks: np.ndarray) -> list[np.ndarray]:
    """Per image, the maximum map value of each mask region (``label_regions`` order).

    The same rule as ``core.metrics.secondary`` (a region is detected iff its peak >= threshold);
    ``check_peaks_match_core`` asserts the equality on real inputs.
    """
    peaks = []
    for m, k in zip(maps, masks, strict=True):
        labels, count = label_regions(k)
        if count == 0:
            peaks.append(np.empty(0))
            continue
        peaks.append(
            np.asarray(ndimage.maximum(m, labels, np.arange(1, count + 1)), dtype=np.float64)
        )
    return peaks


def check_peaks_match_core(maps: np.ndarray, masks: np.ndarray, threshold: float) -> None:
    """Detection flags from :func:`region_peaks` equal those of ``core.metrics.secondary``."""
    from project1.core.metrics.secondary import _region_sizes_and_detection

    _, detected = _region_sizes_and_detection(maps, masks.astype(bool), threshold, 1.0)
    mine = np.concatenate(region_peaks(maps, masks)) >= threshold
    if not np.array_equal(mine, detected):
        raise AssertionError("region peaks disagree with core.metrics.secondary")


def recall_groups(
    peaks: Sequence[np.ndarray],
    regions: Sequence[GridRegion],
    threshold: float,
    images: np.ndarray | None = None,
) -> dict[str, tuple[int, int]]:
    """``{group: (n_detected, n_regions)}`` for all regions and by type, width bucket, half patch.

    ``images`` (positions, repeats allowed) selects a bootstrap resample; ``None`` = all images.
    Every region of every selected image counts: none is skipped.
    """
    by_image: dict[int, list[GridRegion]] = {}
    for r in regions:
        by_image.setdefault(r.image, []).append(r)
    sel = range(len(peaks)) if images is None else images
    tally: dict[str, list[int]] = {}

    def add(key: str, hit: bool) -> None:
        t = tally.setdefault(key, [0, 0])
        t[0] += int(hit)
        t[1] += 1

    for i in sel:
        rs = by_image.get(int(i), [])
        if len(rs) != len(peaks[int(i)]):
            raise AssertionError(f"image {i}: {len(rs)} region attributes, {len(peaks[i])} peaks")
        for r in rs:
            hit = bool(peaks[int(i)][r.label - 1] >= threshold)
            add("all", hit)
            add(f"type:{r.region_type}", hit)
            add(f"width:{width_bucket(r.width)}", hit)
            add("half_patch_644:" + ("under" if r.width < HALF_PATCH_644_PX else "over"), hit)
            if r.size_bin:
                add(f"size:{r.size_bin}", hit)
    return {k: (v[0], v[1]) for k, v in tally.items()}


# ------------------------------------------------------------------------------------------------
# k2b phase C: tiled arms (A2m) -- stitch per-tile maps into the native frame
# ------------------------------------------------------------------------------------------------

UNCOVERED_SCORE = 0.0  # 1 - cosine >= 0: a pixel no tile covers keeps the lowest possible score


def stitch_mean(
    tile_maps: np.ndarray, tiles: Sequence[Sequence[int]], crop: int, native: int
) -> np.ndarray:
    """Mean over the covering tiles of ``tile_maps`` ``(T, crop, crop)`` placed at ``tiles``
    ``[(y, x), ...]`` in a ``native x native`` frame (k2b.md section 3).

    A pixel covered by no tile gets ``UNCOVERED_SCORE``, so a GT region there can only be a miss;
    it is never dropped from a denominator.
    """
    total = np.zeros((native, native))
    count = np.zeros((native, native))
    for m, (y, x) in zip(tile_maps, tiles, strict=True):
        total[y : y + crop, x : x + crop] += m
        count[y : y + crop, x : x + crop] += 1
    out = np.full((native, native), UNCOVERED_SCORE)
    covered = count > 0
    out[covered] = total[covered] / count[covered]
    return out


def tiled_grid_maps(
    group_maps: np.ndarray,
    tiles: Sequence[Sequence[int]],
    crop: int,
    native: int,
    fusion: str,
) -> np.ndarray:
    """Tiled steps 1-3: per tile, token grid -> ``crop`` (``align_corners=True``) -> fusion;
    stitch by the mean over covering tiles at ``native``; bilinear to the 256 grid
    (``align_corners=False``). ``group_maps``: ``(n, T, 3, s, s)``. float64."""
    w_up = bilinear_matrix(group_maps.shape[-1], crop, True)
    w_down = bilinear_matrix(native, GRID, False)
    out = np.empty((group_maps.shape[0], GRID, GRID))
    for i, img in enumerate(group_maps.astype(np.float64)):
        per_tile = []
        for g in img:
            if fusion == "max":
                per_tile.append(np.maximum(w_up @ g[0] @ w_up.T, w_up @ g[1] @ w_up.T))
            elif fusion in ("mean", "S1", "S2"):
                src = {"mean": (g[0] + g[1]) / 2.0, "S1": g[0], "S2": g[1]}[fusion]
                per_tile.append(w_up @ src @ w_up.T)
            else:
                raise ValueError(f"unknown fusion {fusion!r}")
        out[i] = w_down @ stitch_mean(np.stack(per_tile), tiles, crop, native) @ w_down.T
    return out


def postprocess_tiled(
    group_maps: np.ndarray,
    tiles: Sequence[Sequence[int]],
    crop: int,
    native: int,
    fusion: str,
    sigma_patch: float | None,
) -> np.ndarray:
    """Full map path of a tiled arm; ``R_eff = native`` for the sigma (k2b.md section 2).
    ``sigma_patch=None`` = the upstream 5 x 5 sigma-4 kernel (the job's default map)."""
    fused = tiled_grid_maps(group_maps, tiles, crop, native, fusion)
    if sigma_patch is None:
        blurred = np.stack([blur_upstream(m) for m in fused])
    else:
        s = sigma_grid(sigma_patch, native)
        blurred = np.stack([blur_sweep(m, s) for m in fused])
    return blurred.astype(np.float32)


def size_bin_label(area_px: float, patch_size: float, edges: Sequence[float]) -> str:
    """Recall-by-size group of a region: area in patches (``area / patch_size**2``) against
    ``edges`` (``core.metrics.secondary.SIZE_BIN_EDGES``), lower edge inclusive."""
    size = area_px / patch_size**2
    lows = [None, *edges]
    for lo, hi in zip(lows, [*edges, None], strict=True):
        if hi is None or size < hi:
            if lo is None:
                return f"<{hi:g}"
            return f">={lo:g}" if hi is None else f"{lo:g}-{hi:g}"
    raise AssertionError
