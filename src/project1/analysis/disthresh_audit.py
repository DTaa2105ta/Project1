"""Audit of the ``DISthresh`` foreground masks of Casting_class1..3 (k2b phase A, item 3).

Reads TRAIN-side files only: ``<class>/train/good/*.jpg`` and ``<class>/DISthresh/good/*.png``.
No test, dev or holdout file is opened.

Mapping rule checked here: ``train/good/<stem>.jpg`` <-> ``DISthresh/good/<stem>.png`` (same
stem). For every mask: size equal to its image, the set of distinct pixel values (binary = only
{0, 255}), and the foreground fraction (pixel value > 127, the rule ``core.data.read_mask`` uses
for GT masks).

``overlays(...)`` writes contact sheets (image with the mask outline) for a visual check; they go
to a directory the caller chooses (never committed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from project1.core.split import CLASSES

FG_THRESHOLD = 127


def audit_class(root: Path, cls: str) -> dict:
    """File counts, mapping, value set and foreground fraction for one class."""
    train = sorted((root / cls / "train" / "good").glob("*.jpg"))
    masks = sorted((root / cls / "DISthresh" / "good").glob("*.png"))
    train_stems = {p.stem for p in train}
    mask_stems = {p.stem for p in masks}
    values: set[int] = set()
    n_size_mismatch, n_soft, fg, soft_px = 0, 0, [], []
    for m in masks:
        image_path = root / cls / "train" / "good" / f"{m.stem}.jpg"
        with Image.open(m) as im_m, Image.open(image_path) as im:
            if im_m.size != im.size:
                n_size_mismatch += 1
            arr = np.asarray(im_m.convert("L"))
            mode = im_m.mode
        u = set(np.unique(arr).tolist())
        values |= u
        n_soft += not u <= {0, 255}
        fg.append(float((arr > FG_THRESHOLD).mean()))
        soft_px.append(float(((arr > 0) & (arr < 255)).mean()))
    fg_arr = np.asarray(fg) if fg else np.asarray([np.nan])
    return {
        "class": cls,
        "n_train_good": len(train),
        "n_masks": len(masks),
        "n_train_without_mask": len(train_stems - mask_stems),
        "n_mask_without_train": len(mask_stems - train_stems),
        "n_size_mismatch": n_size_mismatch,
        "n_non_binary_masks": n_soft,
        "n_distinct_values": len(values),
        "values_sample": sorted(values)[:6],
        "pil_mode_last": mode if masks else None,
        "fg_fraction_min": float(np.nanmin(fg_arr)),
        "fg_fraction_median": float(np.nanmedian(fg_arr)),
        "fg_fraction_max": float(np.nanmax(fg_arr)),
        "n_empty_masks": int(sum(f == 0 for f in fg)),
        "n_fg_below_1pct": int(sum(f < 0.01 for f in fg)),
        "n_fg_below_0p1pct": int(sum(f < 0.001 for f in fg)),
        "soft_pixel_fraction_median": float(np.median(soft_px)) if soft_px else float("nan"),
        "soft_pixel_fraction_max": float(np.max(soft_px)) if soft_px else float("nan"),
        "n_full_masks": int(sum(f == 1 for f in fg)),
    }


def overlays(root: Path, cls: str, out_dir: Path, n: int = 5, seed: int = 0) -> Path:
    """Contact sheet of ``n`` random image/mask pairs (mask boundary in red), 256 px tiles."""
    masks = sorted((root / cls / "DISthresh" / "good").glob("*.png"))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(masks), size=min(n, len(masks)), replace=False)
    tiles = []
    for i in sorted(pick):
        m = masks[i]
        with Image.open(root / cls / "train" / "good" / f"{m.stem}.jpg") as im:
            rgb = np.asarray(im.convert("RGB").resize((256, 256)), dtype=np.uint8).copy()
        with Image.open(m) as im_m:
            fgm = np.asarray(im_m.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 127
        edge = fgm & ~(
            np.roll(fgm, 1, 0) & np.roll(fgm, -1, 0) & np.roll(fgm, 1, 1) & np.roll(fgm, -1, 1)
        )
        rgb[edge] = (255, 0, 0)
        tiles.append(np.concatenate([rgb, np.repeat(fgm[..., None] * 255, 3, 2).astype(np.uint8)]))
    sheet = np.concatenate(tiles, axis=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"disthresh_{cls}.png"
    Image.fromarray(sheet).save(path)
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("HSS-IAD"))
    ap.add_argument("--overlay-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    rows = [audit_class(args.root, c) for c in CLASSES]
    print(json.dumps(rows, indent=1))
    if args.overlay_dir is not None:
        for c in CLASSES:
            print(overlays(args.root, c, args.overlay_dir))


if __name__ == "__main__":
    main()
