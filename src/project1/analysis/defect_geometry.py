"""Geometry of the dev ground-truth defect regions (k2b phase A, item 2).

Reads **dev** masks only (``split.json`` set ``dev``, label ``defective``), at native size,
binarised with ``core.data.read_mask`` (value > 127). Holdout masks are never opened.

Per region (8-connected component, ``core.metrics.regions.label_regions``):

* ``area``: pixel count.
* ``skeleton``: Zhang-Suen thinning (:func:`zhang_suen`, the 2-D algorithm behind
  ``skimage.morphology.skeletonize``; scikit-image is not a default dependency here).
  Endpoints survive thinning, so a one-pixel line is its own skeleton. Zhang-Suen erases a
  blob that thins to a 2x2 block (e.g. an even-diameter disc); then the skeleton is the set of
  pixels of maximum EDT (the medial centre).
* ``length``: number of skeleton pixels (each pixel counts 1, diagonal steps are not weighted).
* ``width``: median over the skeleton pixels of ``2 * EDT``, where EDT is
  ``scipy.ndimage.distance_transform_edt`` of the region (distance to the nearest background
  pixel centre). Convention: a one-pixel-wide line has EDT 1, hence width 2; widths are biased
  up by about one pixel for thin strokes. Stated, not corrected.
* ``elongation``: ``length / width``.
* ``width_patches[R]``: ``width / (PATCH * native / R)``, i.e. the width in ViT patches when the
  native image is resized to ``R``; ``R = native`` gives native 14 px patches (518 px crops at
  native scale).

**Denominator.** :func:`region_geometry` returns exactly one row per labelled region, whatever
its size (a single pixel included); nothing is filtered. ``tests/analysis/test_defect_geometry.py``
asserts it.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import ndimage

from project1.core.data import PATCH, _split_samples, load_split, read_mask
from project1.core.metrics.regions import label_regions

RESOLUTIONS = (392, 644, 1022)
WIDTH_BUCKETS_PX = (4, 8, 16, 32, 64)  # [0,4) [4,8) [8,16) [16,32) [32,64) [64,inf)
SCRATCH_ELONGATION = 4.0  # length / width >= 4 ...
SCRATCH_RESOLUTION = 644  # ... and width < half a patch at this resolution: "scratch-like"


def _neighbours(img: np.ndarray) -> list[np.ndarray]:
    """P2..P9 (clockwise from north) of every pixel of a zero-padded 0/1 array."""
    p = np.pad(img, 1)
    h, w = img.shape
    s = lambda dy, dx: p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]  # noqa: E731
    return [s(-1, 0), s(-1, 1), s(0, 1), s(1, 1), s(1, 0), s(1, -1), s(0, -1), s(-1, -1)]


def zhang_suen(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen (1984) thinning of a 2-D binary mask; returns a bool skeleton."""
    img = (np.asarray(mask) != 0).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            n = _neighbours(img)
            b = sum(n)
            seq = n + [n[0]]
            a = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            p2, p4, p6, p8 = n[0], n[2], n[4], n[6]
            if step == 0:
                c1, c2 = p2 * p4 * p6, p4 * p6 * p8
            else:
                c1, c2 = p2 * p4 * p8, p2 * p6 * p8
            delete = (img == 1) & (b >= 2) & (b <= 6) & (a == 1) & (c1 == 0) & (c2 == 0)
            if delete.any():
                img[delete] = 0
                changed = True
        if not changed:
            return img.astype(bool)


def region_geometry(mask: np.ndarray) -> list[dict]:
    """One dict per 8-connected region of ``mask``: area, length, width, elongation, bbox."""
    labels, count = label_regions(mask)
    rows = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        region = np.pad(labels[sl] == k, 1)
        edt = ndimage.distance_transform_edt(region)
        skel = zhang_suen(region)
        if not skel.any():  # Zhang-Suen deletes a final 2x2 block (even-sized blobs): use the
            skel = edt == edt.max()  # medial centre, the pixels of maximum EDT, instead
        width = float(np.median(2.0 * edt[skel]))
        length = int(skel.sum())
        rows.append(
            {
                "area": int(region.sum()),
                "length": length,
                "width": width,
                "elongation": length / width,
                "bbox_hw": [sl[0].stop - sl[0].start, sl[1].stop - sl[1].start],
            }
        )
    if len(rows) != count:
        raise AssertionError(f"{len(rows)} rows for {count} regions")
    return rows


def patch_native_px(resolution: int, native: int) -> float:
    """Side of one ViT patch in native pixels when the native image is resized to ``resolution``."""
    return PATCH * native / resolution


def dev_region_table(root: Path, split_file: Path) -> list[dict]:
    """Geometry rows for every region of every dev defective mask (native size)."""
    doc = load_split(split_file)
    rows = []
    for s in _split_samples(root, doc, "dev"):
        if s.mask_path is None:
            continue
        mask = read_mask(s.mask_path)
        native = mask.shape[0]
        if mask.shape[0] != mask.shape[1]:
            raise ValueError(f"{s.id}: non-square mask {mask.shape}")
        for j, g in enumerate(region_geometry(mask)):
            g |= {"id": s.id, "class_name": s.class_name, "region": j, "native": native}
            for r in (*RESOLUTIONS, native):
                g[f"width_patches_{r}"] = g["width"] / patch_native_px(r, native)
            rows.append(g)
    return rows


def bucket_label(width: float, edges: Sequence[float] = WIDTH_BUCKETS_PX) -> str:
    lo = 0
    for e in edges:
        if width < e:
            return f"[{lo},{e})"
        lo = e
    return f"[{lo},inf)"


def summarize(rows: list[dict], classes: Sequence[str]) -> dict:
    """Counts by width bucket, wider-than-half-patch counts and scratch-like counts per class."""
    groups = {c: [r for r in rows if r["class_name"] == c] for c in classes} | {"all": rows}
    out = {}
    for name, rs in groups.items():
        native = rs[0]["native"] if rs else 1024
        half = {r: 0.5 * patch_native_px(r, native) for r in (*RESOLUTIONS, native)}
        thin_limit = half[SCRATCH_RESOLUTION]
        w = np.asarray([r["width"] for r in rs])
        out[name] = {
            "n_regions": len(rs),
            "n_images": len({r["id"] for r in rs}),
            "width_px_quantiles": {q: float(np.quantile(w, q / 100)) for q in (10, 25, 50, 75, 90)}
            if len(w)
            else {},
            "width_buckets_px": {
                b: sum(bucket_label(x) == b for x in w)
                for b in [bucket_label(e - 1e-9) for e in WIDTH_BUCKETS_PX] + ["[64,inf)"]
            },
            "wider_than_half_patch": {str(r): int((w > h).sum()) for r, h in half.items()},
            "half_patch_px": {str(r): h for r, h in half.items()},
            "scratch_like": sum(
                r["elongation"] >= SCRATCH_ELONGATION and r["width"] < thin_limit for r in rs
            ),
            "area_px_median": float(np.median([r["area"] for r in rs])) if rs else float("nan"),
            "length_px_median": float(np.median([r["length"] for r in rs])) if rs else float("nan"),
            "elongation_median": float(np.median([r["elongation"] for r in rs]))
            if rs
            else float("nan"),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("HSS-IAD"))
    ap.add_argument("--split", type=Path, default=Path("split.json"))
    ap.add_argument("--rows-out", type=Path, default=None, help="optional JSON of all rows")
    args = ap.parse_args(argv)
    rows = dev_region_table(args.root, args.split)
    classes = sorted({r["class_name"] for r in rows})
    print(json.dumps(summarize(rows, classes), indent=1))
    if args.rows_out is not None:
        args.rows_out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
