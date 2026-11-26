"""Offline demo: GIFs, a CV still and one self-contained HTML page from saved dev results.

Reads ``scores.json``, ``maps.npy`` and ``inference_metadata.json`` only through
``project1.contracts``, so a holdout id is refused before any image file is opened. No model, no
GPU, no network. Nothing here is a metric: the ``near`` flag below only orders the examples.

Display conventions (the same for every image):

* One colour scale for all maps: ``vmin``/``vmax`` are percentiles of all dev map pixels.
* The cross marks the highest map pixel. It is not a decision; no OK/NG label is shown because no
  threshold has been calibrated.
* ``near`` = that pixel lies within ``NEAR_FRACTION`` of the longer image side of a ground-truth
  defect pixel. It is a selection aid for examples, not a localisation metric.
* The images shown are selected examples; the page and the GIF footer say so.

Output goes to ``demo_out/`` and contains HSS-IAD pixels: it must not be committed.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from project1.core.config import config_hash, load_config
from project1.core.contracts import (
    MAPS_INDEX_FILE,
    InferenceMetadata,
    read_inference_metadata,
    read_maps,
    read_scores,
)
from project1.core.contracts.paths import INFERENCE_METADATA_FILE, LOCAL_ROOT, output_dir
from project1.core.contracts.scores import SCORES_FILE
from project1.core.data import MASK_EXT, MASK_SUFFIX, load_split, read_mask

VMIN_PERCENTILE = 90.0
VMAX_PERCENTILE = 99.9
NEAR_FRACTION = 0.03
MAX_ALPHA = 0.65
GIF_WIDTH = 760  # keeps each GIF small enough for a README
ATTRIBUTION = (
    "Image: HSS-IAD, Casting (Wang et al., arXiv:2504.12689) | non-commercial research demo"
)

PANEL = 440
GAP = 16
HEADER = 56
FOOTER = 64
WIDTH = PANEL * 2 + GAP * 3
HEIGHT = HEADER + PANEL + FOOTER
BG = (17, 20, 24)
FG = (236, 239, 242)
MUTED = (150, 160, 170)
PEAK = (255, 255, 255)
TRUTH = (60, 255, 140)

# Piecewise-linear approximation of a blue -> cyan -> yellow -> red heat scale.
_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_COLOURS = np.array(
    [[30, 40, 150], [0, 180, 220], [90, 220, 90], [255, 210, 0], [225, 20, 20]], dtype=np.float32
)


@dataclass(frozen=True)
class Case:
    image_id: str
    cls: str
    label: int
    score: float
    rank: int  # 1 = highest score among all dev images
    n_images: int
    row: int  # row in maps.npy
    peak_xy: tuple[int, int]  # native pixel coordinates
    near: bool | None  # None for a good image

    @property
    def short_class(self) -> str:
        return self.cls.replace("Casting_class", "Casting class ")


def mask_path_for(data_root: Path, image_id: str) -> Path:
    cls, _, _, name = image_id.split("/")
    return (
        data_root / cls / "ground_truth" / "defective" / (Path(name).stem + MASK_SUFFIX + MASK_EXT)
    )


def resize_map(amap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of one map to ``size`` = (width, height), float32."""
    img = Image.fromarray(np.asarray(amap, dtype=np.float32), mode="F")
    return np.asarray(img.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)


def overlay(rgb: Image.Image, amap: np.ndarray, vmin: float, vmax: float) -> Image.Image:
    """Heat overlay of ``amap`` on ``rgb``; opacity grows with the normalised value."""
    values = resize_map(amap, rgb.size)
    x = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    heat = np.stack([np.interp(x, _STOPS, _COLOURS[:, c]) for c in range(3)], axis=-1)
    alpha = (MAX_ALPHA * x)[..., None]
    out = np.asarray(rgb, dtype=np.float32) * (1 - alpha) + heat * alpha
    return Image.fromarray(out.round().astype(np.uint8))


def peak_of(amap: np.ndarray, size: tuple[int, int]) -> tuple[int, int]:
    """Native (x, y) of the centre of the highest map cell (first one on ties)."""
    row, col = np.unravel_index(int(np.argmax(amap)), amap.shape)
    w, h = size
    return (
        min(int((col + 0.5) * w / amap.shape[1]), w - 1),
        min(int((row + 0.5) * h / amap.shape[0]), h - 1),
    )


def is_near(mask: np.ndarray, xy: tuple[int, int], fraction: float = NEAR_FRACTION) -> bool:
    if not mask.any():
        return False
    ys, xs = np.nonzero(mask)
    radius = fraction * max(mask.shape)
    return bool(np.min((xs - xy[0]) ** 2 + (ys - xy[1]) ** 2) <= radius**2)


def load_cases(
    run_dir: Path, data_root: Path, split_file: Path, config_file: Path, aggregation: str | None
) -> tuple[list[Case], np.ndarray, InferenceMetadata, str]:
    """Dev cases (highest score first), the maps, the inference metadata and the aggregation.

    ``aggregation`` ``None`` means the first entry of the config's ``aggregations``, so the choice
    does not depend on any result.
    """
    split = load_split(split_file)
    cfg = load_config(config_file)
    aggregation = aggregation or cfg.aggregations[0]
    chash = config_hash(cfg)
    scores = read_scores(run_dir / SCORES_FILE, split=split, config_hash=chash)
    maps = read_maps(run_dir, split=split, config_hash=chash)
    meta = read_inference_metadata(
        run_dir / INFERENCE_METADATA_FILE, config_hash=chash, split_hash=split["sha256"]
    )
    if maps.index.image_ids != scores.image_ids():
        raise ValueError(f"{run_dir / MAPS_INDEX_FILE}: image ids differ from {SCORES_FILE}")
    if len({maps.index.run_id, scores.run_id, meta.run_id}) != 1:
        raise ValueError(f"{run_dir}: scores, maps and metadata come from different run ids")
    values = scores.scores_array(aggregation)
    order = np.argsort(-values, kind="stable")
    cases = []
    for rank, i in enumerate(order, start=1):
        r = scores.rows[int(i)]
        with Image.open(data_root / r.image_id) as im:
            size = im.size
        xy = peak_of(maps.maps[int(i)], size)
        near = None
        if r.label == 1:
            mask = read_mask(mask_path_for(data_root, r.image_id))
            if mask.shape != (size[1], size[0]):
                raise ValueError(f"{r.image_id}: mask size differs from image size")
            near = is_near(mask, xy)
        cases.append(
            Case(
                r.image_id, r.class_, r.label, float(values[i]), rank, len(values), int(i), xy, near
            )
        )
    return cases, maps.maps, meta, aggregation


def select(cases: Sequence[Case]) -> dict[str, list[Case]]:
    """Default examples. ``cases`` must be sorted by score, highest first.

    ``hit``: per class, the highest-scored defective image whose peak is near the ground truth.
    ``miss``: the two lowest-scored defective images. ``good``: the highest- and the lowest-scored
    good image (a false-alarm candidate and a quiet one).
    """
    hits: dict[str, Case] = {}
    for c in cases:
        if c.label == 1 and c.near and c.cls not in hits:
            hits[c.cls] = c
    defective = [c for c in cases if c.label == 1]
    good = [c for c in cases if c.label == 0]
    return {
        "hit": [hits[k] for k in sorted(hits)],
        "miss": defective[::-1][:2],
        "good": good[:1] + (good[-1:] if len(good) > 1 else []),
    }


def by_ids(cases: Sequence[Case], ids: Sequence[str]) -> list[Case]:
    """Cases named by the user (full id or a unique part of it), in the order given."""
    out = []
    for wanted in ids:
        found = [c for c in cases if wanted in c.image_id]
        if len(found) != 1:
            raise ValueError(f"{wanted!r} matches {len(found)} dev images, expected exactly 1")
        out.append(found[0])
    return out


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def zoom_box(
    size: tuple[int, int], centre: tuple[int, int], side: int
) -> tuple[int, int, int, int]:
    """Square crop of ``side`` pixels around ``centre``, shifted to stay inside the image."""
    w, h = size
    side = max(1, min(side, w, h))
    x0 = min(max(centre[0] - side // 2, 0), w - side)
    y0 = min(max(centre[1] - side // 2, 0), h - side)
    return (x0, y0, x0 + side, y0 + side)


def defect_region(
    mask: np.ndarray, nearest_to: tuple[int, int] | None = None
) -> tuple[tuple[int, int], int]:
    """Centre (x, y) and longer side of the bounding box of one mask component.

    ``nearest_to`` ``None``: the largest component (first label on ties). Otherwise the component
    holding the defect pixel closest to that (x, y) point (first label on ties), so a zoom that
    claims "near the defect" shows the defect the peak is near, not another one.
    """
    labels, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("mask has no defect pixel")
    if nearest_to is None:
        sizes = ndimage.sum_labels(np.ones_like(labels), labels, index=range(1, n + 1))
        pick = int(np.argmax(sizes))
    else:
        ys, xs = np.nonzero(labels)
        d2 = (xs - nearest_to[0]) ** 2 + (ys - nearest_to[1]) ** 2
        best = d2 == d2.min()
        pick = int(labels[ys[best], xs[best]].min()) - 1
    ys, xs = ndimage.find_objects(labels)[pick]
    centre = ((xs.start + xs.stop) // 2, (ys.start + ys.stop) // 2)
    return centre, max(xs.stop - xs.start, ys.stop - ys.start)


def outline(mask: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Boolean mask -> 1-bit image of its 2 px outline at display ``size``."""
    small = np.asarray(
        Image.fromarray((mask * 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
    )
    small = small > 0
    ring = ndimage.binary_dilation(small, iterations=3) & ~ndimage.binary_dilation(small)
    return Image.fromarray((ring * 255).astype(np.uint8))


def _panel(
    image: Image.Image,
    box: tuple[int, int, int, int],
    mask: np.ndarray | None = None,
    peak: tuple[int, int] | None = None,
    region: tuple[tuple[int, int, int, int], tuple[int, int, int]] | None = None,
) -> Image.Image:
    """``image[box]`` letterboxed into a PANEL square.

    Optional: ground-truth outline, peak cross, and ``region`` = (zoom box, colour), a rectangle
    that links this panel to the zoom beside it.
    """
    crop = image.crop(box)
    scale = PANEL / max(crop.size)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    method = Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.LANCZOS
    shown = crop.resize(size, method)
    if mask is not None:
        ring = outline(mask[box[1] : box[3], box[0] : box[2]], size)
        shown.paste(Image.new("RGB", size, TRUTH), (0, 0), ring)
    d = ImageDraw.Draw(shown)
    if peak is not None and box[0] <= peak[0] < box[2] and box[1] <= peak[1] < box[3]:
        x, y = (peak[0] - box[0]) * scale, (peak[1] - box[1]) * scale
        for colour, width in (((0, 0, 0), 5), (PEAK, 2)):
            d.ellipse([x - 26, y - 26, x + 26, y + 26], outline=colour, width=width)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                d.line([x + 26 * dx, y + 26 * dy, x + 40 * dx, y + 40 * dy], colour, width)
    if region is not None:
        rect, tint = region
        x0, y0, x1, y1 = ((v - box[k % 2]) * scale for k, v in enumerate(rect))
        d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(0, 0, 0), width=5)
        d.rectangle([x0, y0, x1, y1], outline=tint, width=3)
    canvas = Image.new("RGB", (PANEL, PANEL), BG)
    canvas.paste(shown, ((PANEL - size[0]) // 2, (PANEL - size[1]) // 2))
    return canvas


def _frame(case: Case, left: Image.Image, right: Image.Image, titles: tuple[str, str], note: str):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(frame)
    for i, (panel, title) in enumerate(zip((left, right), titles, strict=True)):
        x = GAP + i * (PANEL + GAP)
        d.text((x, 16), title, FG, font=_font(22))
        frame.paste(panel, (x, HEADER))
    truth = "defective" if case.label else "good"
    info = (
        f"{case.short_class} | ground truth: {truth} | anomaly score {case.score:.3f} "
        f"(rank {case.rank} of {case.n_images}, dev)"
    )
    d.text((GAP, HEADER + PANEL + 10), note or info, FG, font=_font(18))
    d.text((GAP, HEADER + PANEL + 38), f"{ATTRIBUTION} | selected example", MUTED, font=_font(13))
    return frame


def case_frames(
    case: Case, data_root: Path, amap: np.ndarray, vmin: float, vmax: float, wipe_steps: int = 8
) -> list[tuple[Image.Image, int]]:
    """Animation of one case as ``(frame, milliseconds)``: input, scan, model peak, ground truth."""
    with Image.open(data_root / case.image_id) as im:
        raw = im.convert("RGB")
    heat = overlay(raw, amap, vmin, vmax)
    full = (0, 0, *raw.size)
    side = max(raw.size) // 8
    peak_box = zoom_box(raw.size, case.peak_xy, side)
    mask = read_mask(mask_path_for(data_root, case.image_id)) if case.label else None
    original = _panel(raw, full)
    frames: list[tuple[Image.Image, int]] = []

    def add(left, right, titles, ms, note=""):
        frames.append((_frame(case, left, right, titles, note), ms))

    blank = Image.new("RGB", (PANEL, PANEL), BG)
    add(
        original,
        blank,
        ("Input", ""),
        1200,
        "One test image. The model was trained on good parts only.",
    )
    for step in range(1, wipe_steps + 1):
        cut = round(raw.width * step / wipe_steps)
        mix = raw.copy()
        mix.paste(heat.crop((0, 0, cut, raw.height)), (0, 0))
        panel = _panel(mix, full)
        x = min(round(PANEL * step / wipe_steps), PANEL - 2)
        ImageDraw.Draw(panel).line([x, 0, x, PANEL], PEAK, 2)
        add(original, panel, ("Input", "Anomaly heatmap"), 80, "Scanning...")
    add(original, _panel(heat, full, peak=case.peak_xy), ("Input", "Anomaly heatmap"), 1600)

    linked = _panel(heat, full, region=(peak_box, PEAK))
    good_note = ""
    if mask is None:
        good_note = "Good part: no defect here. A strong response is a false-alarm candidate."
    add(linked, _panel(raw, peak_box), ("Strongest response", "Zoom: pixels"), 1100)
    add(
        linked,
        _panel(heat, peak_box),
        ("Strongest response", "Zoom: heatmap"),
        2600 if mask is None else 1100,
        good_note,
    )
    if mask is None:
        return frames

    # Near: zoom on the defect the peak is near. Not near: on the largest defect.
    centre, extent = defect_region(mask, case.peak_xy if case.near else None)
    truth_box = zoom_box(raw.size, centre, max(side, extent * 2))
    zoom_title = "Zoom: true defect nearest the peak" if case.near else "Zoom: largest true defect"
    note = (
        "Green = ground truth. The strongest response is near the defect."
        if case.near
        else "Green = ground truth. Not located: the strongest response is elsewhere."
    )
    cross = None if case.near else case.peak_xy  # show where it pointed only when it was wrong
    located = _panel(heat, full, peak=cross, region=(truth_box, TRUTH))
    for image, ms in ((raw, 1600), (heat, 2200)):
        add(
            located,
            _panel(image, truth_box, mask=mask),
            ("Heatmap and true defect", zoom_title),
            ms,
            note,
        )
    return frames


def hero_frames(
    clips: Sequence[Sequence[tuple[Image.Image, int]]],
) -> list[tuple[Image.Image, int]]:
    """All clips in order, preceded by the last frame of the first clip.

    The first frame of a GIF is what a still preview (README thumbnail, a paused player) shows, so
    the hero opens on the finished view of its first case (heatmap and ground truth), not on the
    plain input image.
    """
    if not clips or not clips[0]:
        return []
    return [clips[0][-1], *(f for frames in clips for f in frames)]


def save_gif(path: Path, frames: Sequence[tuple[Image.Image, int]], width: int = GIF_WIDTH) -> None:
    """Looping GIF; each frame gets its own adaptive palette."""
    size = (width, round(HEIGHT * width / WIDTH))
    images = [
        (f if f.size == size else f.resize(size, Image.Resampling.LANCZOS)).quantize(
            colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        for f, _ in frames
    ]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=[ms for _, ms in frames],
        loop=0,
        optimize=True,
        disposal=1,
    )


def cv_still(
    case: Case, data_root: Path, amap: np.ndarray, vmin: float, vmax: float, path: Path
) -> None:
    """Three panels for a printed CV: input, heatmap, zoom on the true defect."""
    with Image.open(data_root / case.image_id) as im:
        raw = im.convert("RGB")
    heat = overlay(raw, amap, vmin, vmax)
    full = (0, 0, *raw.size)
    mask = read_mask(mask_path_for(data_root, case.image_id))
    centre, extent = defect_region(mask, case.peak_xy if case.near else None)
    box = zoom_box(raw.size, centre, max(max(raw.size) // 8, extent * 2))
    panels = (
        ("Input", _panel(raw, full)),
        ("Anomaly heatmap", _panel(heat, full, region=(box, TRUTH))),
        ("Zoom (green = ground truth)", _panel(heat, box, mask=mask)),
    )
    still = Image.new("RGB", (PANEL * 3 + GAP * 4, HEIGHT), BG)
    d = ImageDraw.Draw(still)
    for i, (title, panel) in enumerate(panels):
        x = GAP + i * (PANEL + GAP)
        d.text((x, 16), title, FG, font=_font(22))
        still.paste(panel, (x, HEADER))
    caption = f"{case.short_class} | dev image | anomaly score rank {case.rank} of {case.n_images}"
    d.text((GAP, HEADER + PANEL + 10), caption, FG, font=_font(18))
    d.text((GAP, HEADER + PANEL + 38), f"{ATTRIBUTION} | selected example", MUTED, font=_font(13))
    still.save(path)


def contact_sheet(cases: Sequence[Case], data_root: Path, maps: np.ndarray, vmin, vmax, path: Path):
    """All dev defective images (highest score first) as numbered thumbnails, to pick examples."""
    defective = [c for c in cases if c.label == 1]
    cols, cell, label = 6, 220, 40
    rows = max(1, -(-len(defective) // cols))
    sheet = Image.new("RGB", (cols * cell, rows * (cell + label)), BG)
    d = ImageDraw.Draw(sheet)
    for n, c in enumerate(defective):
        with Image.open(data_root / c.image_id) as im:
            raw = im.convert("RGB")
        heat = overlay(raw, maps[c.row], vmin, vmax)
        mask = read_mask(mask_path_for(data_root, c.image_id))
        thumb = _panel(heat, (0, 0, *raw.size), mask, c.peak_xy).resize((cell, cell))
        x, y = (n % cols) * cell, (n // cols) * (cell + label)
        sheet.paste(thumb, (x, y))
        name = Path(c.image_id).stem
        d.text(
            (x + 4, y + cell + 2),
            f"C{c.cls[-1]} rank {c.rank} {'NEAR' if c.near else 'far'}",
            FG,
            font=_font(14),
        )
        d.text((x + 4, y + cell + 20), name[-28:], MUTED, font=_font(12))
    sheet.save(path)


def _data_uri(path: Path) -> str:
    mime = "image/gif" if path.suffix == ".gif" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _table(rows: Sequence[Sequence[str]]) -> str:
    head, *body = rows
    cells = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    lines = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in body
    )
    return f"<div class=scroll><table><tr>{cells}</tr>{lines}</table></div>"


def render_html(
    sections: Sequence[tuple[str, str, Sequence[Path]]],
    meta: InferenceMetadata,
    aggregation: str,
    metric_files: Sequence[Path],
    closing: str,
    scale: str,
) -> str:
    out = io.StringIO()
    out.write(
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        "<title>Small-defect anomaly detection on cast parts</title><style>"
        f"body{{background:rgb{BG};color:rgb{FG};font:16px/1.5 system-ui,sans-serif;"
        "max-width:980px;margin:0 auto;padding:24px}"
        "img{max-width:100%;height:auto;margin:8px 0;border-radius:6px}"
        ".scroll{overflow-x:auto}table{border-collapse:collapse;margin:8px 0}"
        "td,th{border:1px solid #3a424c;padding:4px 10px;text-align:left}"
        f"p.m,small{{color:rgb{MUTED}}}</style>"
        "<h1>Small-defect anomaly detection on cast parts</h1>"
        "<p>Dinomaly2 (DINOv2 ViT-S/14 with registers), trained on good images only. "
        f"Results below are on the dev split. Image score: {html.escape(aggregation)}.</p>"
        f"<p class=m>One colour scale for all images ({html.escape(scale)}). No OK/NG decision: "
        "thresholds are not calibrated. The animations are selected examples, "
        "not a measure of performance.</p>"
    )
    for title, text, files in sections:
        if not files:
            continue
        out.write(f"<h2>{html.escape(title)}</h2><p class=m>{html.escape(text)}</p>")
        for f in files:
            out.write(f"<img alt='{html.escape(f.stem)}' src='{_data_uri(f)}'>")
    out.write("<h2>Benchmark</h2>")
    if not metric_files:
        out.write("<p><b>Quality metrics: pending.</b> No metric file was given to this page.</p>")
    for f in metric_files:
        with f.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        if rows:
            out.write(f"<h3>{html.escape(f.stem)}</h3>{_table(rows)}")
    out.write(
        _table(
            [
                ["Inference (measured)", "Value"],
                ["GPU", meta.gpu_type],
                [
                    "Median latency per image (warm, batch 1)",
                    f"{meta.latency_median_seconds * 1000:.1f} ms",
                ],
                ["Peak VRAM", f"{meta.peak_vram_gib:.3f} GiB"],
                ["Dev images", str(meta.n_images)],
                ["Resolution", f"{meta.resolution} px"],
            ]
        )
    )
    out.write("<h2>Provenance</h2>")
    out.write(
        _table(
            [
                ["Field", "Value"],
                ["run_id", meta.run_id],
                ["attempt", str(meta.attempt)],
                ["config_hash", meta.config_hash],
                ["split_hash", meta.split_hash],
            ]
        )
    )
    if closing:
        out.write(f"<p><b>{html.escape(closing)}</b></p>")
    out.write(f"<p><small>{html.escape(ATTRIBUTION)}</small></p></html>")
    return out.getvalue()


def build(args: argparse.Namespace) -> Path:
    data_root, out = Path(args.data), Path(args.out)
    run_dir = (
        Path(args.run_dir) if args.run_dir else output_dir(args.run_id, args.attempt, args.runs)
    )
    cases, maps, meta, aggregation = load_cases(
        run_dir, data_root, Path(args.split), Path(args.config), args.aggregation
    )
    percentiles = [args.vmin_percentile, args.vmax_percentile]
    vmin, vmax = (float(v) for v in np.percentile(maps, percentiles))
    out.mkdir(parents=True, exist_ok=True)
    contact_sheet(cases, data_root, maps, vmin, vmax, out / "contact_sheet.png")

    chosen = select(cases)
    for key in ("hit", "miss", "good"):
        ids = getattr(args, key)
        if ids:
            chosen[key] = by_ids(cases, ids)
            wanted = 0 if key == "good" else 1
            wrong = [c.image_id for c in chosen[key] if c.label != wanted]
            if wrong:
                raise ValueError(f"--{key}: wrong ground-truth label for {wrong}")
    # A hand-picked "hit" must really be near the ground truth, otherwise the title would be false.
    far = [c.image_id for c in chosen["hit"] if not c.near]
    if far:
        raise ValueError(f"--hit: the strongest response is not near the defect for {far}")

    files: dict[str, list[Path]] = {}
    animations = {
        key: [case_frames(c, data_root, maps[c.row], vmin, vmax) for c in group]
        for key, group in chosen.items()
    }
    for key, clips in animations.items():
        files[key] = []
        for n, frames in enumerate(clips, start=1):
            path = out / f"{key}_{n}.gif"
            save_gif(path, frames, args.gif_width)
            files[key].append(path)
    files["hero"] = []
    if animations["hit"]:
        hero = out / "hero.gif"
        save_gif(hero, hero_frames(animations["hit"]), args.gif_width)
        files["hero"].append(hero)
        # A PDF CV cannot play a GIF: one still per hit, to choose from.
        for n, c in enumerate(chosen["hit"], start=1):
            cv_still(c, data_root, maps[c.row], vmin, vmax, out / f"cv_still_{n}.png")

    page = render_html(
        [
            (
                "Localization examples",
                "Defective images whose strongest response is near the ground truth. "
                "Not a detection result: no threshold is set.",
                files["hit"],
            ),
            ("Low-scored defective images", "The lowest-scored defective images.", files["miss"]),
            ("Good parts", "The highest- and lowest-scored good images.", files["good"]),
        ],
        meta,
        aggregation,
        [Path(p) for p in args.metrics_csv],
        args.closing,
        f"percentiles {args.vmin_percentile:g} to {args.vmax_percentile:g} of all dev map pixels",
    )
    index = out / "index.html"
    index.write_text(page, encoding="utf-8", newline="\n")

    print(f"colour scale: vmin={vmin:.6f} vmax={vmax:.6f} (all dev maps)")
    for key, group in chosen.items():
        for c in group:
            print(f"{key:5s} rank {c.rank:3d} score {c.score:.4f} near={c.near} {c.image_id}")
    for path in sorted(out.glob("*")):
        print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")
    return index


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Offline HTML + GIF demo from saved dev results.")
    p.add_argument("--run-id")
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--runs", default=LOCAL_ROOT, help="local mirror of the project1-runs Volume")
    p.add_argument("--run-dir", help="directory with maps.npy, scores.json (instead of --run-id)")
    p.add_argument("--data", default="HSS-IAD")
    p.add_argument("--split", default="split.json")
    p.add_argument("--config", default="configs/round0.yaml")
    p.add_argument("--aggregation", help="default: first entry of the config's aggregations")
    p.add_argument("--out", default="demo_out")
    p.add_argument("--gif-width", type=int, default=GIF_WIDTH)
    p.add_argument("--vmin-percentile", type=float, default=VMIN_PERCENTILE)
    p.add_argument("--vmax-percentile", type=float, default=VMAX_PERCENTILE)
    p.add_argument("--metrics-csv", action="append", default=[], help="table to show (repeatable)")
    p.add_argument("--closing", default="", help="one closing sentence for the page")
    for key in ("hit", "miss", "good"):
        p.add_argument(f"--{key}", action="append", default=[], help=f"pick {key} examples by id")
    args = p.parse_args(argv)
    if not args.run_dir and not args.run_id:
        p.error("give --run-id or --run-dir")
    build(args)


if __name__ == "__main__":
    main()
