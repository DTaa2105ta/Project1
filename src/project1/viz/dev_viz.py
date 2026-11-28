"""Per-image visualisation of every dev image from one inference attempt (Refs #36).

CPU only, no torch: the anomaly maps and image scores come from the checkpoint forward pass of the
batch inference job (``modal_jobs/infer.py`` -> ``outputs/<run-id>/attempt-<n>/``) and are read
here through ``project1.core.contracts``. Nothing here detects anything: the only thresholds are
the frozen pixel-FPR ones (config ``recall_by_size.pixel_fpr_targets``), computed with
``core.metrics.secondary.pixel_threshold_at_fpr`` on the 256 x 256 maps of the dev good images.
They are **in-sample** (built and shown on the same dev images) and are labelled
"pixel-FPR x% on dev good images (in-sample)", never as a decision.

Grids and conventions (the same as the pixel metrics, ``pipeline.score_cell``):

* Maps are 256 x 256 (``MAP_GRID``). Ground-truth masks are brought to that grid with
  ``core.data.resize_mask``; regions are 8-connected (``core.metrics.regions.label_regions``).
* Predicted region at a threshold: a connected component of ``map >= threshold`` on the 256 grid.
  Its box and area are measured on that grid and also given in native pixels (x scale).
* A ground-truth region is ``hit`` at a threshold iff the highest map value inside it is
  ``>= threshold`` (the recall-by-size rule of ``core.metrics.secondary``); its size bucket uses
  ``SIZE_BIN_EDGES`` in 392 px patch units (``score_cell.recall_patch_size``).
* Display: one fixed colour scale for every image, ``vmin``/``vmax`` = percentiles
  ``demo.VMIN_PERCENTILE``/``demo.VMAX_PERCENTILE`` of all dev map pixels. ``overlay.png`` upsamples
  the map with ``demo.resize_map`` (Pillow bilinear) to the native size. The pixel metrics
  themselves never upsample (evaluation grid 256, ``reports/mask_loss/report.md``); predicted
  masks are shown at native size by nearest-neighbour repetition of the 256 grid cells.

Output: ``<out>/<run-id>/class<k>/<label>_<file stem>/`` per image, plus ``manifest.json``,
``summary.csv``, ``index.html`` and ``README.txt`` at the root. It contains HSS-IAD pixels: never
commit it (``/demo_out/`` is gitignored).

Run::

    uv run p1 dev-viz --run-id <run-id> --attempt <n> [--parity-attempt <m>]
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from project1.core.config import config_hash, load_config
from project1.core.contracts import (
    MAP_GRID,
    InferenceMetadata,
    ScoresFile,
    assert_dev_only,
    read_inference_metadata,
    read_maps,
    read_scores,
)
from project1.core.contracts.paths import INFERENCE_METADATA_FILE, LOCAL_ROOT, output_dir
from project1.core.contracts.scores import SCORES_FILE
from project1.core.data import PATCH, load_split, read_mask, resize_image, resize_mask
from project1.core.metrics.regions import label_regions
from project1.core.metrics.secondary import SIZE_BIN_EDGES, pixel_threshold_at_fpr
from project1.viz import demo

DEFAULT_OUT = Path("demo_out") / "dev_viz"
LAUNCH_RECORDS = Path("reports") / "infer_dev" / "results"
LABEL_NAMES = {0: "good", 1: "defective"}
IMAGE_FILES = (
    "input.png",
    "input_model.png",
    "anomaly_map_256.npy",
    "heatmap.png",
    "heatmap_relative.png",
    "overlay.png",
    "mask_fpr1.png",
    "mask_fpr5.png",
    "contours.png",
    "panel.png",
    "result.json",
)
DEFECTIVE_ONLY_FILES = ("gt_mask.png",)
RESULT_KEYS = (
    "image_id",
    "class",
    "label",
    "scores",
    "rank_among_dev_good",
    "thresholds",
    "peak",
    "predicted_regions",
    "gt_regions",
    "timing",
    "provenance",
)
RELATIVE_STAMP = "relative scale, not comparable across images"
GT_LEGEND = "ground truth, evaluation only"
RED = (235, 30, 30)
ORANGE = (255, 150, 0)
GREEN = demo.TRUTH
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# =================================================================================================
# pure functions (CPU tests)
# =================================================================================================


def threshold_label(target: float) -> str:
    """``pixel-FPR 1% on dev good images (in-sample)`` for ``target`` 0.01."""
    return f"pixel-FPR {target * 100:g}% on dev good images (in-sample)"


def threshold_key(target: float) -> str:
    """``pixel_fpr_0.01`` for ``target`` 0.01 (a JSON key)."""
    return f"pixel_fpr_{target:g}"


def mask_file(target: float) -> str:
    """``mask_fpr1.png`` for ``target`` 0.01."""
    return f"mask_fpr{target * 100:g}.png"


def color_scale(maps: np.ndarray) -> tuple[float, float]:
    """``(vmin, vmax)``: the demo percentiles of all map pixels (one scale for every image)."""
    vmin, vmax = np.percentile(maps, [demo.VMIN_PERCENTILE, demo.VMAX_PERCENTILE])
    return float(vmin), float(vmax)


@dataclass(frozen=True)
class PixelThreshold:
    target: float
    threshold: float
    achieved_fpr: float  # fraction of dev good pixels >= threshold (never above target)

    def as_dict(self) -> dict:
        return {
            "pixel_fpr_target": self.target,
            "threshold": self.threshold,
            "achieved_pixel_fpr": self.achieved_fpr,
            "rule": threshold_label(self.target),
            "convention": "map value >= threshold, on the 256 x 256 map grid",
        }


def pixel_thresholds(good_maps: np.ndarray, targets: Sequence[float]) -> list[PixelThreshold]:
    """One threshold per frozen target from the maps of the good images (empty masks)."""
    empty = np.zeros(good_maps.shape, dtype=np.uint8)
    out = []
    for target in targets:
        thr = pixel_threshold_at_fpr(good_maps, empty, target)
        out.append(PixelThreshold(float(target), thr, float(np.mean(good_maps >= thr))))
    return out


@dataclass(frozen=True)
class Region:
    """A connected region on the map grid; ``bbox`` = (x0, y0, x1, y1), end exclusive."""

    bbox: tuple[int, int, int, int]
    area_px: int
    max_value: float
    mean_value: float
    pixels: np.ndarray  # bool (H, W) on the grid


def regions_of(binary: np.ndarray, amap: np.ndarray) -> list[Region]:
    """8-connected regions of ``binary`` (label order), with the map values inside them."""
    labels, count = label_regions(binary)
    out = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        pixels = labels == k
        values = amap[pixels]
        ys, xs = sl
        out.append(
            Region(
                bbox=(xs.start, ys.start, xs.stop, ys.stop),
                area_px=int(pixels.sum()),
                max_value=float(values.max()),
                mean_value=float(values.mean()),
                pixels=pixels,
            )
        )
    return out


def to_native_box(
    bbox: tuple[int, int, int, int], grid: int, size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Grid box -> native pixel box (x0, y0, x1, y1), end exclusive; ``size`` = (w, h)."""
    sx, sy = size[0] / grid, size[1] / grid
    x0, y0, x1, y1 = bbox
    return (round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy))


def size_bucket(size_patches: float, edges: Sequence[float] = SIZE_BIN_EDGES) -> str:
    """Group of the recall-by-size metric, lower edge inclusive: ``<1``, ``1-2``, ..., ``>=4``."""
    edges = list(edges)
    if size_patches < edges[0]:
        return f"<{edges[0]:g}"
    for low, high in zip(edges, edges[1:], strict=False):
        if low <= size_patches < high:
            return f"{low:g}-{high:g}"
    return f">={edges[-1]:g}"


def higher_than(score: float, good_scores: Sequence[float]) -> int:
    """Number of dev good images whose score is strictly below ``score``."""
    return int(np.sum(np.asarray(good_scores) < score))


def image_folder(root: Path, cls: str, label: int, image_id: str) -> Path:
    """``root/class<k>/<label>_<file stem>`` for ``Casting_class<k>/test/<label>/<file>``."""
    return root / f"class{cls[-1]}" / f"{LABEL_NAMES[label]}_{Path(image_id).stem}"


def region_records(
    amap: np.ndarray,
    gt_grid: np.ndarray | None,
    thresholds: Sequence[PixelThreshold],
    native_size: tuple[int, int],
    patch_size: float,
) -> tuple[dict, list[dict], dict[float, np.ndarray]]:
    """Predicted regions per threshold, ground-truth regions with their hits, binary masks.

    ``gt_grid`` is the ground-truth mask on the map grid (``None`` for a good image: no
    ``overlaps_gt`` and no ground-truth region). Returns ``(predicted, gt, masks)`` where
    ``predicted`` maps ``threshold_key`` to a list of dicts and ``masks`` maps target to the bool
    ``map >= threshold`` array.
    """
    grid = amap.shape[0]
    scale = (native_size[0] / grid) * (native_size[1] / grid)
    predicted: dict[str, list[dict]] = {}
    masks: dict[float, np.ndarray] = {}
    for t in thresholds:
        binary = amap >= t.threshold
        masks[t.target] = binary
        rows = []
        for r in regions_of(binary, amap):
            rows.append(
                {
                    "bbox_grid": list(r.bbox),
                    "bbox_native": list(to_native_box(r.bbox, grid, native_size)),
                    "area_px_grid": r.area_px,
                    "area_px_native_equiv": round(r.area_px * scale),
                    "max_map_value": r.max_value,
                    "mean_map_value": r.mean_value,
                    "overlaps_gt": None if gt_grid is None else bool(gt_grid[r.pixels].any()),
                }
            )
        predicted[threshold_key(t.target)] = rows
    gt: list[dict] = []
    if gt_grid is not None:
        for r in regions_of(gt_grid.astype(bool), amap):
            size = r.area_px / patch_size**2
            gt.append(
                {
                    "bbox_grid": list(r.bbox),
                    "bbox_native": list(to_native_box(r.bbox, grid, native_size)),
                    "area_px_grid": r.area_px,
                    "size_patches_392": size,
                    "size_bucket": size_bucket(size),
                    "max_map_value": r.max_value,
                    "hit": {
                        threshold_key(t.target): bool(r.max_value >= t.threshold)
                        for t in thresholds
                    },
                }
            )
    return predicted, gt, masks


def score_parity(new: ScoresFile, ref: ScoresFile, tolerance: float) -> dict[str, dict]:
    """Per aggregation: the largest |new - ref| over the images (same ids required)."""
    if new.image_ids() != ref.image_ids():
        raise ValueError("the two score files hold different image ids")
    out = {}
    for agg in ref.aggregations:
        diff = np.abs(new.scores_array(agg) - ref.scores_array(agg))
        i = int(np.argmax(diff))
        out[agg] = {
            "max_abs_diff": float(diff[i]),
            "image_id": ref.image_ids()[i],
            "tolerance": tolerance,
            "within": bool(diff[i] <= tolerance),
        }
    return out


# =================================================================================================
# drawing (Pillow only)
# =================================================================================================


def colourise(x: np.ndarray) -> np.ndarray:
    """Values in [0, 1] -> uint8 RGB with the demo's heat scale."""
    x = np.clip(x, 0.0, 1.0)
    rgb = np.stack([np.interp(x, demo._STOPS, demo._COLOURS[:, c]) for c in range(3)], axis=-1)
    return rgb.round().astype(np.uint8)


def _text(d: ImageDraw.ImageDraw, xy, text: str, size: int = 16, fill=demo.FG) -> None:
    d.text(xy, text, fill, font=demo._font(size))


def heatmap_image(
    amap: np.ndarray, vmin: float, vmax: float, title: str, stamp: str = "", side: int = 512
) -> Image.Image:
    """The 256 map (nearest-neighbour to ``side``) with a vertical colour bar and its limits."""
    x = (amap - vmin) / max(vmax - vmin, 1e-12)
    heat = Image.fromarray(colourise(x)).resize((side, side), Image.Resampling.NEAREST)
    bar_w, pad, top = 22, 12, 40
    width = side + pad * 3 + bar_w + 90
    canvas = Image.new("RGB", (width, side + top + (34 if stamp else 12)), demo.BG)
    d = ImageDraw.Draw(canvas)
    _text(d, (pad, 10), title, 16)
    canvas.paste(heat, (pad, top))
    ramp = np.linspace(1.0, 0.0, side)[:, None].repeat(bar_w, axis=1)
    bx = pad * 2 + side
    canvas.paste(Image.fromarray(colourise(ramp)), (bx, top))
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + round((1 - frac) * (side - 1))
        d.line([bx + bar_w, y, bx + bar_w + 5, y], fill=demo.FG)
        _text(d, (bx + bar_w + 8, y - 7), f"{vmin + frac * (vmax - vmin):.4g}", 13)
    if stamp:
        _text(d, (pad, top + side + 8), stamp, 15, fill=ORANGE)
    return canvas


def _ring(binary: np.ndarray, width: int = 3) -> np.ndarray:
    """Outer outline of a bool mask, ``width`` pixels."""
    return ndimage.binary_dilation(binary, iterations=width) & ~binary


def _dashed(ring: np.ndarray, period: int = 16) -> np.ndarray:
    ys, xs = np.indices(ring.shape)
    return ring & (((xs + ys) // (period // 2)) % 2 == 0)


def _paint(rgb: np.ndarray, where: np.ndarray, colour) -> None:
    rgb[where] = colour


def _dashed_rect(d: ImageDraw.ImageDraw, box, colour, width: int = 3, dash: int = 10) -> None:
    x0, y0, x1, y1 = box
    for fixed in (y0, y1):
        for s in range(x0, x1, dash * 2):
            d.line([s, fixed, min(s + dash, x1), fixed], colour, width)
    for fixed in (x0, x1):
        for s in range(y0, y1, dash * 2):
            d.line([fixed, s, fixed, min(s + dash, y1)], colour, width)


def upsample_nearest(binary: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bool grid mask -> bool native mask (``size`` = (w, h)), nearest-neighbour."""
    img = Image.fromarray(binary.astype(np.uint8) * 255)
    return np.asarray(img.resize(size, Image.Resampling.NEAREST)) > 0


def contours_image(
    rgb: Image.Image,
    masks: Mapping[float, np.ndarray],
    predicted: Mapping[str, list[dict]],
    targets: Sequence[float],
    gt_native: np.ndarray | None,
    peak_xy: tuple[int, int],
) -> Image.Image:
    """Input + predicted outlines and boxes (first target red solid, second orange dashed),
    green ground-truth outline, peak marker, and a legend strip below the image."""
    size = rgb.size
    base = np.asarray(rgb.convert("RGB")).copy()
    width = max(2, round(max(size) / 340))
    styles = {targets[0]: (RED, False), **{t: (ORANGE, True) for t in targets[1:]}}
    for t in reversed(list(targets)):  # first target drawn last, on top
        colour, dashed = styles[t]
        ring = _ring(upsample_nearest(masks[t], size), width)
        _paint(base, _dashed(ring) if dashed else ring, colour)
    if gt_native is not None:
        _paint(base, _ring(gt_native, width), GREEN)
    img = Image.fromarray(base)
    d = ImageDraw.Draw(img)
    for t in reversed(list(targets)):
        colour, dashed = styles[t]
        for r in predicted[threshold_key(t)]:
            x0, y0, x1, y1 = r["bbox_native"]
            box = (x0 - 4, y0 - 4, x1 + 3, y1 + 3)
            if dashed:
                _dashed_rect(d, box, colour, width)
            else:
                d.rectangle(box, outline=colour, width=width)
    x, y = peak_xy
    for colour, w in ((BLACK, width + 3), (WHITE, width)):
        for dx, dy in ((1, 1), (1, -1)):
            d.line([x - 14 * dx, y - 14 * dy, x + 14 * dx, y + 14 * dy], colour, w)
    entries = [
        (RED, False, f"predicted region, {threshold_label(targets[0])}"),
        *((ORANGE, True, f"predicted region, {threshold_label(t)}") for t in targets[1:]),
        (GREEN, False, GT_LEGEND),
        (WHITE, False, "x = highest map value"),
    ]
    line_h = 26
    canvas = Image.new("RGB", (size[0], size[1] + line_h * len(entries) + 12), demo.BG)
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    for n, (colour, dashed, text) in enumerate(entries):
        y0 = size[1] + 8 + n * line_h
        if dashed:
            _dashed_rect(d, (10, y0 + 4, 46, y0 + 18), colour, 3, 6)
        else:
            d.rectangle((10, y0 + 4, 46, y0 + 18), outline=colour, width=3)
        _text(d, (58, y0), text, 17)
    return canvas


def fit(img: Image.Image, side: int) -> Image.Image:
    """``img`` letterboxed into a ``side`` x ``side`` tile."""
    scale = side / max(img.size)
    shown = img.resize(
        (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
        Image.Resampling.LANCZOS,
    )
    tile = Image.new("RGB", (side, side), demo.BG)
    tile.paste(shown, ((side - shown.width) // 2, (side - shown.height) // 2))
    return tile


def panel_image(tiles: Sequence[tuple[str, Image.Image]], header: Sequence[str]) -> Image.Image:
    """Tiles side by side under a header of text lines (attribution in the footer)."""
    side, gap, line_h = 360, 10, 24
    top = 12 + line_h * len(header) + 30
    canvas = Image.new("RGB", (gap + len(tiles) * (side + gap), top + side + 34), demo.BG)
    d = ImageDraw.Draw(canvas)
    for n, line in enumerate(header):
        _text(d, (gap, 10 + n * line_h), line, 18)
    for n, (title, img) in enumerate(tiles):
        x = gap + n * (side + gap)
        _text(d, (x, top - 26), title, 16)
        canvas.paste(fit(img, side), (x, top))
    _text(d, (gap, top + side + 8), demo.ATTRIBUTION, 13, fill=demo.MUTED)
    return canvas


# =================================================================================================
# the run
# =================================================================================================


def find_launch_record(records_dir: Path, run_id: str, attempt: int) -> dict | None:
    """The inference launch record that wrote ``attempt`` of ``run_id`` (``None`` if absent)."""
    for path in sorted(Path(records_dir).glob(f"{run_id}.launch-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("ok") and record.get("attempt") == attempt:
            return record | {"_path": path.as_posix()}
    return None


def _save_png(img: Image.Image | np.ndarray, path: Path) -> None:
    (img if isinstance(img, Image.Image) else Image.fromarray(img)).save(path)


def render_image(
    *,
    folder: Path,
    image_id: str,
    cls: str,
    label: int,
    data_root: Path,
    mask_path: Path | None,
    amap: np.ndarray,
    scores: Mapping[str, float],
    good_scores: Mapping[str, Sequence[float]],
    primary: str,
    thresholds: Sequence[PixelThreshold],
    vmin: float,
    vmax: float,
    resolution: int,
    patch_size: float,
    provenance: Mapping[str, object],
    latency_median_seconds: float | None,
) -> dict:
    """Every per-image file of the layout in the module docstring; returns ``result.json``."""
    t0 = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(data_root / image_id) as im:
        im.load()
        original = im.copy()
    rgb = original.convert("RGB")
    size = rgb.size
    original.save(folder / "input.png")
    model_input = resize_image(original, resolution)  # what the model saw, before mean/std
    _save_png(
        (model_input.transpose(1, 2, 0) * 255).round().astype(np.uint8), folder / "input_model.png"
    )
    np.save(folder / "anomaly_map_256.npy", amap, allow_pickle=False)

    gt_native = gt_grid = None
    if label == 1:
        gt_native = read_mask(mask_path)
        if gt_native.shape != (size[1], size[0]):
            raise ValueError(f"{image_id}: mask size differs from image size")
        gt_grid = resize_mask(gt_native, MAP_GRID)
        _save_png(gt_native.astype(np.uint8) * 255, folder / "gt_mask.png")

    _save_png(
        heatmap_image(
            amap, vmin, vmax, f"anomaly map 256x256, fixed run scale [{vmin:.4g}, {vmax:.4g}]"
        ),
        folder / "heatmap.png",
    )
    lo, hi = float(amap.min()), float(amap.max())
    _save_png(
        heatmap_image(amap, lo, hi, "anomaly map 256x256, per-image min-max", stamp=RELATIVE_STAMP),
        folder / "heatmap_relative.png",
    )
    over = demo.overlay(rgb, amap, vmin, vmax)
    over.save(folder / "overlay.png")

    predicted, gt, masks = region_records(amap, gt_grid, thresholds, size, patch_size)
    targets = [t.target for t in thresholds]
    for t in targets:
        _save_png(upsample_nearest(masks[t], size).astype(np.uint8) * 255, folder / mask_file(t))
    row, col = np.unravel_index(int(np.argmax(amap)), amap.shape)
    peak_xy = demo.peak_of(amap, size)
    contours = contours_image(rgb, masks, predicted, targets, gt_native, peak_xy)
    contours.save(folder / "contours.png")

    if gt_native is not None:
        gt_tile = rgb.copy()
        gt_tile.paste(Image.new("RGB", size, GREEN), (0, 0), demo.outline(gt_native, size))
        gt_title = "ground truth (evaluation only)"
    else:
        gt_tile, gt_title = Image.new("RGB", size, demo.BG), "ground truth: none (good image)"
    n_good = len(good_scores[primary])
    rank = {
        agg: {"higher_than": higher_than(scores[agg], good_scores[agg]), "n_dev_good": n_good}
        for agg in scores
    }
    header = [
        f"{image_id}",
        f"{cls} | ground truth label: {LABEL_NAMES[label]} | "
        + " | ".join(f"{a} {v:.5f}" for a, v in scores.items()),
        f"{primary} score higher than {rank[primary]['higher_than']} of {n_good} dev good images",
    ]
    panel = panel_image(
        [
            ("input", rgb),
            (gt_title, gt_tile),
            ("heatmap (fixed run scale)", Image.open(folder / "heatmap.png")),
            ("overlay (fixed run scale)", over),
            ("predicted regions vs ground truth", contours),
        ],
        header,
    )
    panel.save(folder / "panel.png")

    result = {
        "image_id": image_id,
        "class": cls,
        "label": {"value": label, "name": LABEL_NAMES[label]},
        "scores": dict(scores),
        "rank_among_dev_good": rank,
        "thresholds": {threshold_key(t.target): t.as_dict() for t in thresholds},
        "peak": {
            "grid_xy": [int(col), int(row)],
            "native_xy": list(peak_xy),
            "value": float(amap[row, col]),
            "inside_gt": None if gt_grid is None else bool(gt_grid[row, col]),
        },
        "predicted_regions": predicted,
        "gt_regions": gt,
        "timing": {
            "inference_latency_median_seconds_run": latency_median_seconds,
            "inference_latency_note": "median per image of the whole attempt (batch 1); "
            "per-image inference times are not stored by the job",
            "render_seconds": round(time.perf_counter() - t0, 3),
        },
        "provenance": dict(provenance),
    }
    (folder / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return result


def _index_html(run_id: str, rows: Sequence[dict], primary: str) -> str:
    parts = [
        "<!doctype html><html lang=en><meta charset=utf-8>",
        f"<title>Dev visualisation {html.escape(run_id)}</title><style>",
        f"body{{background:rgb{demo.BG};color:rgb{demo.FG};font:15px/1.5 system-ui,sans-serif;"
        "margin:0 auto;max-width:1900px;padding:20px}a{color:#8cf}img{max-width:100%}"
        "section{margin-bottom:40px}.c{border-top:1px solid #333;padding:10px 0}</style>",
        f"<h1>Dev visualisation: {html.escape(run_id)}</h1>",
        "<p>Every dev image (none dropped), one section per class, sorted by "
        f"{html.escape(primary)} score (highest first). Thresholds are pixel-FPR targets on dev "
        "good images (in-sample); they are not a decision. "
        f"<a href='manifest.json'>manifest.json</a> | <a href='summary.csv'>summary.csv</a> | "
        "<a href='README.txt'>README.txt</a></p>",
    ]
    for cls in sorted({r["class"] for r in rows}):
        group = sorted((r for r in rows if r["class"] == cls), key=lambda r: -r["scores"][primary])
        parts.append(f"<section><h2>{html.escape(cls)} ({len(group)} images)</h2>")
        for r in group:
            rel = html.escape(r["folder"])
            links = " | ".join(
                f"<a href='{rel}/{f}'>{f}</a>"
                for f in (*IMAGE_FILES, *(DEFECTIVE_ONLY_FILES if r["label"]["value"] else ()))
            )
            parts.append(
                f"<div class=c><b>{html.escape(r['image_id'])}</b> ({r['label']['name']}, "
                f"{primary} {r['scores'][primary]:.5f})<br><img loading=lazy "
                f"src='{rel}/panel.png'><br><small>{links}</small></div>"
            )
        parts.append("</section>")
    parts.append(f"<p><small>{html.escape(demo.ATTRIBUTION)}</small></p></html>")
    return "".join(parts)


README = """Dev visualisation of one inference attempt (Refs #36).
Contains HSS-IAD pixels: never commit.

Root
  manifest.json   provenance (run_id, attempt, checkpoint sha256, config/split hashes), colour
                  scale vmin/vmax, the pixel thresholds and their rule, counts, parity check.
  summary.csv     one row per dev image: scores, rank among dev good images, region counts.
  index.html      every image, one section per class, sorted by score (relative links).
  README.txt      this file.

class<k>/<label>_<file stem>/   one folder per dev image
  input.png              the original image pixels.
  input_model.png        the image the model saw (bicubic resize to the run resolution, before
                         mean/std normalisation).
  gt_mask.png            ground-truth mask at native size (defective images only); used for
                         evaluation and display only, never by the model.
  anomaly_map_256.npy    the raw float32 256x256 map from the checkpoint forward pass, unchanged.
  heatmap.png            the map with the fixed run scale (vmin/vmax = p90/p99.9 of all dev map
                         pixels) and a colour bar: comparable across images.
  heatmap_relative.png   the map with its own min-max: NOT comparable across images.
  overlay.png            heat on the input; map upsampled bilinearly to the native size.
  mask_fpr1.png          map >= the pixel-FPR 1% threshold (dev good images, in-sample), shown at
  mask_fpr5.png          native size; the same at pixel-FPR 5%.
  contours.png           input + red outlines/boxes of the 1% regions, orange dashed of the 5%
                         regions, green ground-truth outline (evaluation only), x at the map peak.
  panel.png              input | ground truth | heatmap | overlay | contours, with the scores.
  result.json            scores, rank among dev good images, thresholds and rule, peak, every
                         predicted region (box, area, max/mean map value, overlap with the ground
                         truth), every ground-truth region (size bucket, hit at each threshold),
                         timing and provenance.

Thresholds are computed on the dev good images they are shown on (in-sample). They are not an
OK/NG decision. A ground-truth region is "hit" when the highest map value inside it reaches the
threshold (the recall-by-size rule).
"""


def build(args: argparse.Namespace) -> Path:
    split = load_split(args.split)
    cfg = load_config(args.config)
    chash = config_hash(cfg)
    run_dir = (
        Path(args.run_dir) if args.run_dir else output_dir(args.run_id, args.attempt, args.runs)
    )
    scores = read_scores(run_dir / SCORES_FILE, split=split, config_hash=chash)
    maps_data = read_maps(run_dir, split=split, config_hash=chash)
    meta: InferenceMetadata = read_inference_metadata(
        run_dir / INFERENCE_METADATA_FILE, config_hash=chash, split_hash=split["sha256"]
    )
    ids = scores.image_ids()
    if maps_data.index.image_ids != ids:
        raise ValueError(f"{run_dir}: map ids differ from score ids")
    assert_dev_only(ids, split, source="dev-viz image ids")
    if len({maps_data.index.run_id, scores.run_id, meta.run_id}) != 1:
        raise ValueError(f"{run_dir}: scores, maps and metadata come from different run ids")
    maps = np.asarray(maps_data.maps)
    labels = scores.labels_array()
    targets = list(cfg.recall_by_size.pixel_fpr_targets)
    thresholds = sorted(pixel_thresholds(maps[labels == 0], targets), key=lambda t: t.target)
    vmin, vmax = color_scale(maps)
    primary = cfg.aggregations[0]
    good_scores = {a: scores.scores_array(a)[labels == 0].tolist() for a in scores.aggregations}
    patch_size = PATCH * MAP_GRID / cfg.resolutions[0]
    record = find_launch_record(Path(args.launch_records), meta.run_id, meta.attempt)

    provenance = {
        "run_id": meta.run_id,
        "attempt": meta.attempt,
        "resolution": meta.resolution,
        "checkpoint_sha256": record.get("checkpoint_sha256") if record else None,
        "config_hash": chash,
        "split_hash": split["sha256"],
        "gpu_type": meta.gpu_type,
        "inference_git_commit": meta.git_commit,
    }
    parity = None
    if args.parity_attempt:
        from project1.pipeline.inference import RUN_TOLERANCE

        ref_dir = output_dir(meta.run_id, args.parity_attempt, args.runs)
        ref = read_scores(ref_dir / SCORES_FILE, split=split, config_hash=chash)
        parity = {"reference": ref_dir.as_posix(), **score_parity(scores, ref, RUN_TOLERANCE)}
        for agg in scores.aggregations:
            p = parity[agg]
            print(
                f"parity {agg}: max |diff| {p['max_abs_diff']:.3e} ({p['image_id']}), "
                f"tolerance {p['tolerance']:g}, within {p['within']}"
            )

    out = Path(args.out) / meta.run_id
    data_root = Path(args.data)
    rows, summary = [], []
    for i, image_id in enumerate(ids):
        row = scores.rows[i]
        folder = image_folder(out, row.class_, row.label, image_id)
        mask_path = demo.mask_path_for(data_root, image_id) if row.label == 1 else None
        result = render_image(
            folder=folder,
            image_id=image_id,
            cls=row.class_,
            label=row.label,
            data_root=data_root,
            mask_path=mask_path,
            amap=np.array(maps[i], dtype=np.float32),
            scores={a: row.scores[a] for a in scores.aggregations},
            good_scores=good_scores,
            primary=primary,
            thresholds=thresholds,
            vmin=vmin,
            vmax=vmax,
            resolution=meta.resolution,
            patch_size=patch_size,
            provenance=provenance,
            latency_median_seconds=meta.latency_median_seconds,
        )
        rel = folder.relative_to(out).as_posix()
        rows.append(result | {"folder": rel})
        line = {
            "image_id": image_id,
            "class": row.class_,
            "label": LABEL_NAMES[row.label],
            "folder": rel,
            **{f"score_{a}": row.scores[a] for a in scores.aggregations},
            f"higher_than_dev_good_{primary}": result["rank_among_dev_good"][primary][
                "higher_than"
            ],
            "peak_inside_gt": result["peak"]["inside_gt"],
            "n_gt_regions": len(result["gt_regions"]),
        }
        for t in thresholds:
            key = threshold_key(t.target)
            line[f"n_pred_regions_{key}"] = len(result["predicted_regions"][key])
            line[f"n_gt_hit_{key}"] = sum(g["hit"][key] for g in result["gt_regions"])
        summary.append(line)
        print(f"[{i + 1}/{len(ids)}] {rel}")

    counts: dict[str, dict[str, int]] = {}
    for r in summary:
        counts.setdefault(r["class"], {"good": 0, "defective": 0})[r["label"]] += 1
    manifest = {
        "provenance": provenance,
        "launch_record": record.get("_path") if record else None,
        "inference_dir": run_dir.as_posix(),
        "n_images": len(ids),
        "counts": counts,
        "colour_scale": {
            "vmin": vmin,
            "vmax": vmax,
            "rule": f"percentiles {demo.VMIN_PERCENTILE:g} / {demo.VMAX_PERCENTILE:g} of all "
            f"{len(ids)} dev maps (256x256 pixels)",
        },
        "thresholds": [t.as_dict() for t in thresholds],
        "primary_aggregation": primary,
        "conventions": {
            "map_grid": MAP_GRID,
            "regions": "8-connected, on the 256 grid (core.metrics.regions.label_regions)",
            "gt_on_grid": "core.data.resize_mask(native mask, 256)",
            "gt_hit": "max map value inside the ground-truth region >= threshold",
            "size_bucket": f"area / patch_size^2 with patch_size {patch_size:g} grid px "
            f"(392 px patch units); edges {list(SIZE_BIN_EDGES)}, lower edge inclusive",
            "overlay_upsample": "demo.resize_map: Pillow bilinear, 256 -> native size",
            "mask_display": "256 grid cells repeated to native size (nearest)",
            "per_layer_group_maps": "not saved: the adapter does not expose them",
        },
        "parity": parity,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out / "index.html").write_text(_index_html(meta.run_id, rows, primary), encoding="utf-8")
    (out / "README.txt").write_text(README, encoding="utf-8", newline="\n")
    print(f"colour scale vmin {vmin:.6f} vmax {vmax:.6f}")
    for t in thresholds:
        print(
            f"{threshold_label(t.target)}: threshold {t.threshold:.6f}, "
            f"achieved {t.achieved_fpr:.5f}"
        )
    print(f"wrote {len(ids)} image folders under {out.as_posix()}")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Per-image dev visualisation of one attempt.")
    p.add_argument("--run-id")
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--runs", default=LOCAL_ROOT, help="local mirror of the project1-runs Volume")
    p.add_argument("--run-dir", help="directory with maps.npy, scores.json (instead of --run-id)")
    p.add_argument("--parity-attempt", type=int, help="attempt to compare the scores with")
    p.add_argument("--launch-records", default=str(LAUNCH_RECORDS))
    p.add_argument("--data", default="HSS-IAD")
    p.add_argument("--split", default="split.json")
    p.add_argument("--config", default="configs/round0.yaml")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args(argv)
    if not args.run_dir and not args.run_id:
        p.error("give --run-id or --run-dir")
    build(args)


if __name__ == "__main__":
    main()
