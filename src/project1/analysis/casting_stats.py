"""Image statistics for HSS-IAD Casting_class1..3 (task #5, replaces plan 4.3 table).

CPU only. Aggregates only: no per-image values and nothing that looks like a split are written.

Run (from the repo root, with the dataset in ``HSS-IAD/``)::

    uv run python -m project1.casting_stats --data HSS-IAD --out reports/casting_stats

Definitions (also written into report.md):

* Defect region: 8-connected component (``scipy.ndimage.label``, 3x3 structure) of the binary
  mask (pixel value > 127).
* Defect area %: mask pixels / all pixels at native resolution.
* Region area in patches at resolution R: the binary mask is resized to RxR as a float image
  with Pillow BILINEAR (antialiased reduction), re-binarised at >= 0.5, labelled (8-connected);
  patches = pixels of the largest region / 14**2. An image whose mask has no region left after
  resizing has largest = 0 patches (counted as < 1 patch).
* Brightness: mean of the 8-bit grayscale (``Image.convert("L")``) of the image file, averaged
  over images (each image has equal weight).
* Medians use ``numpy.median`` (mean of the two middle values for an even count).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

CLASSES = ("class1", "class2", "class3")
RESOLUTIONS = (392, 644, 1022)
PATCH = 14
EXPECTED_SIZE = (1024, 1024)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MASK_SUFFIX = "_mask"
MASK_THRESHOLD = 127
_EIGHT = np.ones((3, 3), dtype=bool)

# Plan 4.3 values (v0.8). Order: class1, class2, class3, pooled (None = not given).
# kind: how "unchanged" is decided (rounded to the plan's own precision).
PLAN_43: list[tuple[str, str, list[float | None], int]] = [
    ("train (good)", "train_good", [440, 1242, 341, 2023], 0),
    ("test good", "test_good", [12, 39, 18, 69], 0),
    ("test defective", "test_defective", [19, 49, 23, 91], 0),
    ("masks paired", "masks_paired", [19, 49, 23, 91], 0),
    ("median defect area % / image", "median_area_pct", [0.61, 0.35, 0.27, None], 2),
    ("median regions / image", "median_regions", [14, 9, 6, None], 0),
    ("median largest region @392 (patches)", "median_largest_392", [0.44, 0.43, 0.58, None], 2),
    ("share largest < 1 patch @392 (%)", "share_lt1_392", [89, 78, 91, None], 0),
    ("median largest region @644 (patches)", "median_largest_644", [1.20, 1.15, 1.57, None], 2),
    ("est. median largest region @1022 (patches)", "median_largest_1022", [3.0, 2.9, 3.9, None], 1),
    ("brightness train", "brightness_train", [33.4, 42.6, 33.4, None], 1),
    ("brightness test good", "brightness_test_good", [47.1, 44.4, 36.1, None], 1),
]
PLAN_FOREGROUND = [440, 1242, 95]


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def _label_count_and_largest(mask: np.ndarray) -> tuple[int, int]:
    labeled, n = ndimage.label(mask, structure=_EIGHT)
    if n == 0:
        return 0, 0
    return n, int(np.bincount(labeled.ravel())[1:].max())


def largest_region_patches(mask: np.ndarray, res: int) -> float:
    """Largest 8-connected region of ``mask`` (bool) after resizing to res x res, in patches."""
    img = Image.fromarray(mask.astype(np.float32), mode="F")
    small = np.asarray(img.resize((res, res), Image.Resampling.BILINEAR)) >= 0.5
    return _label_count_and_largest(small)[1] / PATCH**2


def mask_stats(mask: np.ndarray) -> dict:
    """Per-mask values: area fraction, region count (8-conn.), largest region per resolution."""
    n_regions, _ = _label_count_and_largest(mask)
    return {
        "area_pct": 100.0 * float(mask.mean()),
        "regions": n_regions,
        "largest": {r: largest_region_patches(mask, r) for r in RESOLUTIONS},
    }


def _brightness(path: Path) -> float:
    with Image.open(path) as im:
        return float(np.asarray(im.convert("L"), dtype=np.float64).mean())


def analyze_class(root: Path) -> tuple[dict, dict, list[dict]]:
    """Return (summary, raw per-image lists for pooling, issues) for one class folder."""
    issues: list[dict] = []
    name = root.name.removeprefix("Casting_")

    def note(kind: str, path: Path, detail: str = "") -> None:
        issues.append(
            {
                "class": name,
                "kind": kind,
                "file": path.relative_to(root).as_posix(),
                "detail": detail,
            }
        )

    def read_bright(folder: Path) -> list[float]:
        vals = []
        for p in _images(folder):
            try:
                with Image.open(p) as im:
                    size = im.size
                if size != EXPECTED_SIZE:
                    note("not_1024x1024", p, f"{size[0]}x{size[1]}")
                vals.append(_brightness(p))
            except Exception as e:  # unreadable file: list it, do not skip silently
                note("unreadable_image", p, type(e).__name__)
        return vals

    train = read_bright(root / "train" / "good")
    test_good = read_bright(root / "test" / "good")

    defect_imgs = _images(root / "test" / "defective")
    mask_dir = root / "ground_truth" / "defective"
    masks = {p.name: p for p in _images(mask_dir)}
    used: set[str] = set()
    per = {"area_pct": [], "regions": [], **{f"largest_{r}": [] for r in RESOLUTIONS}}
    n_paired = 0
    for p in defect_imgs:
        mname = p.stem + MASK_SUFFIX + ".png"
        if mname not in masks:
            note("defective_image_without_mask", p)
            continue
        used.add(mname)
        mp = masks[mname]
        try:
            with Image.open(p) as im:
                isize = im.size
                im.load()
            with Image.open(mp) as m:
                msize = m.size
                arr = np.asarray(m.convert("L")) > MASK_THRESHOLD
        except Exception as e:
            note("unreadable_image_or_mask", p, type(e).__name__)
            continue
        if isize != EXPECTED_SIZE:
            note("not_1024x1024", p, f"{isize[0]}x{isize[1]}")
        if msize != isize:
            note("mask_size_differs_from_image", mp, f"mask {msize}, image {isize}")
            continue
        n_paired += 1
        s = mask_stats(arr)
        per["area_pct"].append(s["area_pct"])
        per["regions"].append(s["regions"])
        for r in RESOLUTIONS:
            per[f"largest_{r}"].append(s["largest"][r])
    for mname, mp in masks.items():
        if mname not in used:
            note("mask_without_defective_image", mp)

    foreground = len(_images(root / "DISthresh" / "good"))
    raw = {"train": train, "test_good": test_good, **per}
    summary = _summarize(len(train), len(test_good), len(defect_imgs), n_paired, foreground, raw)
    return summary, raw, issues


def _med(v: list[float]) -> float | None:
    return round(float(np.median(v)), 4) if v else None


def _mean(v: list[float]) -> float | None:
    return round(float(np.mean(v)), 4) if v else None


def _summarize(n_train, n_tg, n_td, n_paired, foreground, raw) -> dict:
    out = {
        "train_good": n_train,
        "test_good": n_tg,
        "test_defective": n_td,
        "masks_paired": n_paired,
        "masks_unpaired": n_td - n_paired,
        "foreground_files": foreground,
        "median_area_pct": _med(raw["area_pct"]),
        "median_regions": _med(raw["regions"]),
        "brightness_train": _mean(raw["train"]),
        "brightness_test_good": _mean(raw["test_good"]),
    }
    for r in RESOLUTIONS:
        v = raw[f"largest_{r}"]
        out[f"median_largest_{r}"] = _med(v)
        out[f"share_lt1_{r}"] = round(100.0 * float(np.mean(np.asarray(v) < 1)), 4) if v else None
    return out


def analyze(data: Path) -> tuple[dict, list[dict]]:
    summaries, raws, issues = {}, {}, []
    for c in CLASSES:
        s, raw, iss = analyze_class(data / f"Casting_{c}")
        summaries[c], raws[c] = s, raw
        issues += iss
    pooled_raw = {k: sum((raws[c][k] for c in CLASSES), []) for k in raws["class1"]}
    cnt = {
        k: sum(summaries[c][k] for c in CLASSES)
        for k in ("train_good", "test_good", "test_defective", "masks_paired", "foreground_files")
    }
    summaries["pooled"] = _summarize(
        cnt["train_good"],
        cnt["test_good"],
        cnt["test_defective"],
        cnt["masks_paired"],
        cnt["foreground_files"],
        pooled_raw,
    )
    result = {
        "definitions": {
            "region_connectivity": 8,
            "mask_threshold": f"> {MASK_THRESHOLD}",
            "patch_px": PATCH,
            "resolutions": list(RESOLUTIONS),
            "resize_interpolation": "PIL BILINEAR on float mask, re-binarised at >= 0.5",
            "brightness": "mean of grayscale (convert L) per image, then mean over images",
        },
        "classes": summaries,
        "issues": issues,
    }
    return result, issues


def _fmt(v, nd: int) -> str:
    return "n/a" if v is None else (f"{v:.{nd}f}" if nd else f"{v:.0f}")


def comparison_rows(summaries: dict) -> list[dict]:
    rows = []
    for label, key, plan, nd in PLAN_43:
        for col, c in enumerate((*CLASSES, "pooled")):
            pv = plan[col]
            if pv is None:
                continue
            nv = summaries[c][key]
            if nv is None:
                continue
            diff = nv - pv
            same = round(nv, nd) == round(pv, nd)
            rows.append(
                {
                    "row": label,
                    "col": c,
                    "plan": pv,
                    "new": nv,
                    "diff": diff,
                    "same": same,
                    "nd": nd,
                }
            )
    return rows


def render_report(result: dict) -> str:
    S = result["classes"]
    cols = (*CLASSES, "pooled")
    L: list[str] = []
    a = L.append
    a("# Casting 1-3 data statistics (task #5, v2)")
    a("")
    a("All numbers are [M] (our measurement) unless marked *estimate*. Aggregates only.")
    a("")
    a("## How to reproduce")
    a("")
    a("```bash")
    a("uv run python -m project1.casting_stats --data HSS-IAD --out reports/casting_stats")
    a("```")
    a("")
    a("This rewrites `summary.json` and `report.md`; two runs give byte-identical `summary.json`.")
    a("")
    a("## Definitions")
    a("")
    d = result["definitions"]
    a(
        f"- **Defect region**: {d['region_connectivity']}-connected component of the binary mask "
        f"(pixel value {d['mask_threshold']}), `scipy.ndimage.label` with a 3x3 structure."
    )
    a("- **Defect area %**: mask pixels / all pixels, at native 1024x1024.")
    a(
        f"- **Area in patches**: the mask is resized to R x R ({d['resize_interpolation']}), "
        f"regions are labelled again, and the largest region's pixel count is divided by "
        f"{PATCH}^2 = {PATCH**2}. R = 392, 644, 1022. A mask with no region left after resizing "
        "counts as 0 patches (i.e. < 1 patch)."
    )
    a(
        "- **Brightness**: mean of the 8-bit grayscale (`convert('L')`) of the image file, per "
        "image; class values are the mean over images."
    )
    a("- **Pairing**: `test/defective/X.jpg` <-> `ground_truth/defective/X_mask.png`.")
    a("- Medians: `numpy.median`. Medians of defect statistics use only images with a usable mask.")
    a("")
    a("## Counts")
    a("")
    a("| | " + " | ".join(cols) + " |")
    a("|---|" + "---|" * len(cols))
    for k, lab in (
        ("train_good", "train (good)"),
        ("test_good", "test good"),
        ("test_defective", "test defective"),
        ("masks_paired", "defective with mask"),
        ("masks_unpaired", "defective without mask"),
        ("foreground_files", "foreground files (DISthresh)"),
    ):
        a(f"| {lab} | " + " | ".join(str(S[c][k]) for c in cols) + " |")
    a("")
    a("## Defect statistics")
    a("")
    a("| | " + " | ".join(cols) + " |")
    a("|---|" + "---|" * len(cols))
    for k, lab, nd in (
        ("median_area_pct", "median defect area (% of image)", 2),
        ("median_regions", "median regions / image", 1),
        *[(f"median_largest_{r}", f"median largest region @{r} (patches)", 2) for r in RESOLUTIONS],
        *[(f"share_lt1_{r}", f"share largest < 1 patch @{r} (%)", 1) for r in RESOLUTIONS],
        ("brightness_train", "mean brightness, train", 1),
        ("brightness_test_good", "mean brightness, test good", 1),
    ):
        a(f"| {lab} | " + " | ".join(_fmt(S[c][k], nd) for c in cols) + " |")
    a("")
    a(
        "Per-class numbers are descriptive only (few images); pooled numbers are the "
        "meaningful ones."
    )
    a("")
    a("## Comparison with plan 4.3")
    a("")
    a(
        'Plan values come from the v1 script. "Same" means equal after rounding to the plan\'s own '
        "precision. The 1022px plan row is an *estimate* in the plan; here it is measured with the "
        "definition above."
    )
    a("")
    a("| row | column | plan 4.3 | new [M] | difference | same? |")
    a("|---|---|---|---|---|---|")
    rows = comparison_rows(S)
    for r in rows:
        nd = r["nd"] if r["nd"] == 0 else max(r["nd"], 2)
        a(
            f"| {r['row']} | {r['col']} | {_fmt(r['plan'], r['nd'])} | {_fmt(r['new'], nd)} | "
            f"{r['diff']:+.{nd}f} | {'yes' if r['same'] else '**NO**'} |"
        )
    fg = [S[c]["foreground_files"] for c in CLASSES]
    a(
        f"| foreground files | class1/2/3 | {PLAN_FOREGROUND} | {fg} | "
        f"{[f - p for f, p in zip(fg, PLAN_FOREGROUND, strict=True)]} | "
        f"{'yes' if fg == PLAN_FOREGROUND else '**NO**'} |"
    )
    a("")

    def group(flag: bool) -> str:
        g: dict[str, list[str]] = {}
        for r in rows:
            if r["same"] == flag:
                g.setdefault(r["row"], []).append(r["col"])
        return "; ".join(f"{k} ({', '.join(v)})" for k, v in g.items()) or "none"

    a("**Differ from plan 4.3:** " + group(False) + ".")
    a("")
    a("**Unchanged:** " + group(True) + ".")
    a("")
    a(
        "The v1 script's exact definitions (resize method, connectivity, brightness) are not "
        "recorded in the plan, so the cause of small differences is unknown [H: method "
        "differences]. No difference is interpreted here."
    )
    a("")
    a("## Plan 4.3 claims not checked here")
    a("")
    a(
        "- Visual confirmation that defects are visible and masks outline them (human check; no "
        "number is given)."
    )
    a("- Duplicate / near-duplicate check between train and test: #6.")
    a(
        "- 12,075 real images vs README's 8,580, and class3 foreground 95 vs 341 train images: #7. "
        "Foreground file counts above are plain file counts, not an explanation."
    )
    a("- The class mapping to the paper's C1-C3 (owner decision O5, not verified from data).")
    a("")
    a("## Caveats")
    a("")
    a(
        f"- class1 has only {S['class1']['test_good']} test-good images, so its train -> test-good "
        "brightness difference is not reliable. No conclusion is drawn from it."
    )
    a("")
    a("## Data issues")
    a("")
    iss = result["issues"]
    if not iss:
        a(
            "None: all images are readable and 1024x1024, and every defective image pairs with a "
            "mask and vice versa."
        )
    else:
        a("| class | kind | file | detail |")
        a("|---|---|---|---|")
        for i in iss:
            a(f"| {i['class']} | {i['kind']} | {i['file']} | {i['detail']} |")
    a("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("HSS-IAD"))
    ap.add_argument("--out", type=Path, default=Path("reports/casting_stats"))
    args = ap.parse_args(argv)
    result, _ = analyze(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    (args.out / "summary.json").write_bytes(text.encode("utf-8"))
    (args.out / "report.md").write_bytes(render_report(result).encode("utf-8"))
    print(f"wrote {args.out / 'summary.json'} and {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
