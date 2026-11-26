"""Count files and probe the class3 foreground gap (task #7).

CPU only, read-only on the dataset. Run (repo root, dataset in ``HSS-IAD/``)::

    uv run python -m project1.count_discrepancies --data HSS-IAD --out reports/discrepancies

Kinds: ``real`` = image under train/ or test/; ``mask`` = ground_truth/; ``foreground`` =
DISthresh/. Outputs: ``counts.csv``, ``class3_train_without_foreground.csv``, ``summary.json``.
Matching rule: a train image ``X.jpg`` has a foreground file iff ``DISthresh/good/X.png`` exists
(same stem, case-sensitive).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from project1.analysis.count_discrepancies_report import PLAN_TOTAL, render_report

CLASSES = ("class1", "class2", "class3")
SUBDIRS = (
    ("train/good", "real"),
    ("test/good", "real"),
    ("test/defective", "real"),
    ("ground_truth/defective", "mask"),
    ("DISthresh/good", "foreground"),
)
CSV_FIELDS = ["name", "date", "hour", "suffix", "width", "height", "brightness", "bytes"]
STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{3})(.*)$")


def _files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))


def count_rows(data: Path) -> list[dict]:
    rows = []
    for c in CLASSES:
        for sub, kind in SUBDIRS:
            ext = Counter(p.suffix.lower() for p in _files(data / f"Casting_{c}" / sub))
            for e, n in sorted(ext.items()):
                rows.append({"class": c, "subdir": sub, "kind": kind, "ext": e, "count": n})
    return rows


def _profile(path: Path) -> dict:
    with Image.open(path) as im:
        size = im.size
        has_exif = bool(im.getexif())
        bright = float(np.asarray(im.convert("L")).mean())
    m = STAMP.match(path.stem)
    return {
        "name": path.name,
        "date": m.group(1) if m else "",
        "hour": m.group(2) if m else "",
        "suffix": m.group(6) if m else "",
        "width": size[0],
        "height": size[1],
        "brightness": round(bright, 2),
        "bytes": path.stat().st_size,
        "has_exif": has_exif,
        "stamp": m.group(0)[:23] if m else "",
        "mtime": path.stat().st_mtime,
    }


def class_gap(data: Path, c: str) -> tuple[list[dict], list[dict]]:
    train = _files(data / f"Casting_{c}" / "train/good")
    fg = {p.stem for p in _files(data / f"Casting_{c}" / "DISthresh/good")}
    with_fg = [p for p in train if p.stem in fg]
    without = [p for p in train if p.stem not in fg]
    train_stems = {p.stem for p in train}
    orphans = sorted(fg - train_stems)
    test_stems = {
        p.stem for s in ("test/good", "test/defective") for p in _files(data / f"Casting_{c}" / s)
    }
    flags = [p.stem in fg for p in train]
    by_stamp: dict[str, list[bool]] = {}
    for p, fl in zip(train, flags, strict=True):
        m = STAMP.match(p.stem)
        by_stamp.setdefault(m.group(0)[:23] if m else p.stem, []).append(fl)
    prof_wo = [_profile(p) for p in without]
    prof_w = [_profile(p) for p in with_fg]
    return prof_wo, [
        {
            "class": c,
            "train": len(train),
            "with_foreground": len(with_fg),
            "without_foreground": len(without),
            "foreground_without_train_match": len(orphans),
            "foreground_matching_test_image": len(set(orphans) & test_stems),
            "runs_in_sorted_name_order": 1
            + sum(a != b for a, b in zip(flags, flags[1:], strict=False)),
            "stamps_all_with": sum(all(v) for v in by_stamp.values()),
            "stamps_all_without": sum(not any(v) for v in by_stamp.values()),
            "stamps_mixed": sum(len(set(v)) > 1 for v in by_stamp.values()),
            "_with": prof_w,
        }
    ]


def _summ(profiles: list[dict]) -> dict:
    if not profiles:
        return {}
    b = [p["brightness"] for p in profiles]
    nb = [p["bytes"] for p in profiles]
    stamps = sorted(p["stamp"] for p in profiles)
    mt = [p["mtime"] for p in profiles]
    return {
        "stamp_first": stamps[0],
        "stamp_last": stamps[-1],
        "distinct_stamps": len(set(stamps)),
        "bytes_mean": round(float(np.mean(nb))),
        "bytes_min": min(nb),
        "bytes_max": max(nb),
        "with_exif": sum(p["has_exif"] for p in profiles),
        "mtime_span_s": round(max(mt) - min(mt), 1),
        "n": len(profiles),
        "dates": dict(sorted(Counter(p["date"] for p in profiles).items())),
        "suffix": dict(sorted(Counter(p["suffix"] for p in profiles).items())),
        "sizes": dict(Counter(f"{p['width']}x{p['height']}" for p in profiles)),
        "brightness_mean": round(float(np.mean(b)), 2),
        "brightness_min": min(b),
        "brightness_max": max(b),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("HSS-IAD"))
    ap.add_argument("--out", type=Path, default=Path("reports/discrepancies"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    rows = count_rows(a.data)
    with open(a.out / "counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class", "subdir", "kind", "ext", "count"])
        w.writeheader()
        w.writerows(rows)

    summary: dict = {"real_images_by_class": {}, "gap": {}}
    for c in CLASSES:
        summary["real_images_by_class"][c] = sum(
            r["count"] for r in rows if r["class"] == c and r["kind"] == "real"
        )
        wo, meta = class_gap(a.data, c)
        m = meta[0]
        with_p = m.pop("_with")
        m["profile_without"] = _summ(wo)
        m["profile_with"] = _summ(with_p)
        summary["gap"][c] = m
        if c == "class3" and wo:
            with open(a.out / "class3_train_without_foreground.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(wo)
    summary["real_images_total"] = sum(summary["real_images_by_class"].values())
    summary["gap_to_plan_total"] = PLAN_TOTAL - summary["real_images_total"]
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (a.out / "report.md").write_text(render_report(rows, summary), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
