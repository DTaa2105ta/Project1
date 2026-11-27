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
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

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


# --- report: reports/discrepancies/report.md from the measured summary; every number comes from
# the counts rows or the summary dict, none is typed by hand (merged from
# ``count_discrepancies_report``, Refs #38).

REPORT_SUBDIRS = (  # column order of the report table
    "train/good",
    "test/good",
    "test/defective",
    "ground_truth/defective",
    "DISthresh/good",
)
PLAN_TOTAL = 12075  # plan 4.3, whole dataset (v1 script)
README_TOTAL = 8580  # HSS-IAD README [P]


def _n(rows: list[dict], c: str, sub: str) -> int:
    return sum(r["count"] for r in rows if r["class"] == c and r["subdir"] == sub)


def _profile_table(g: dict) -> list[str]:
    w, wo = g["profile_with"], g["profile_without"]

    def row(label: str, f: Callable[[dict], str]) -> str:
        return f"| {label} | {f(wo)} | {f(w)} |"

    return [
        "| property | without foreground | with foreground |",
        "|---|---|---|",
        row("image size", lambda p: ", ".join(p["sizes"])),
        row(
            "mean brightness (min-max)",
            lambda p: f"{p['brightness_mean']} ({p['brightness_min']}-{p['brightness_max']})",
        ),
        row(
            "capture dates (mm-dd:n)",
            lambda p: " ".join(f"{k[5:]}:{v}" for k, v in p["dates"].items()),
        ),
        row("name suffix", lambda p: " ".join(f"{k}:{v}" for k, v in p["suffix"].items())),
        row("first - last timestamp", lambda p: f"{p['stamp_first']} - {p['stamp_last']}"),
        row("distinct timestamps", lambda p: str(p["distinct_stamps"])),
        row(
            "JPEG bytes mean (min-max)",
            lambda p: f"{p['bytes_mean']} ({p['bytes_min']}-{p['bytes_max']})",
        ),
        row("images with EXIF", lambda p: str(p["with_exif"])),
        row("file mtime span (s)", lambda p: str(p["mtime_span_s"])),
    ]


def render_report(rows: list[dict], sm: dict) -> str:
    tot = {s: sum(_n(rows, c, s) for c in CLASSES) for s in REPORT_SUBDIRS}
    exts: dict[str, set[str]] = {}
    for r in rows:
        exts.setdefault(r["subdir"], set()).add(r["ext"])
    real = sm["real_images_total"]
    g = sm["gap"]["class3"]
    L = [
        "# Count discrepancies (task #7)",
        "",
        "Generated by `uv run python -m project1.count_discrepancies --data HSS-IAD "
        "--out reports/discrepancies`. Every number is [M] from that run unless marked [P].",
        "Files: `counts.csv`, `summary.json`, `class3_train_without_foreground.csv`.",
        "",
        "## Outcomes",
        "",
        "| Question | Outcome |",
        "|---|---|",
        f"| (a) {PLAN_TOTAL:,} real images vs README {README_TOTAL:,} | **Unexplained** |",
        "| (b) class3 foreground vs train | **Partly explained** (what: yes; why: no) |",
        "",
        "## (a) Real-image total",
        "",
        "Local `HSS-IAD/` holds Casting 1-3 only. Real = image under train/ or test/.",
        "",
        "| class | " + " | ".join(REPORT_SUBDIRS) + " | real images |",
        "|---|" + "---|" * (len(REPORT_SUBDIRS) + 1),
    ]
    for c in CLASSES:
        cells = " | ".join(str(_n(rows, c, s)) for s in REPORT_SUBDIRS)
        L.append(f"| {c} | {cells} | {sm['real_images_by_class'][c]} |")
    L.append("| total | " + " | ".join(str(tot[s]) for s in REPORT_SUBDIRS) + f" | **{real}** |")
    L += [
        "",
        "Extensions: "
        + "; ".join(f"`{s}` {', '.join(sorted(exts[s]))}" for s in REPORT_SUBDIRS if s in exts)
        + ". Per-extension counts are in `counts.csv`. Hidden files (`.DS_Store`) are not counted.",
        "",
        f"Reconciliation: plan 4.3 gives {PLAN_TOTAL:,} real images for the whole dataset "
        f"(v1 script, not kept). Local Casting 1-3 has {real:,}. **Difference: "
        f"{sm['gap_to_plan_total']:,}**, which would have to be in the 4 subclasses not on disk "
        "(KolektorSDD, KolektorSDD2, Magnetic-tile-defect, STEEL). That cannot be verified here. "
        f"The README figure ({README_TOTAL:,}) is {PLAN_TOTAL - README_TOTAL:,} below the plan "
        f"figure and {README_TOTAL - real:,} above our Casting 1-3 count.",
        "",
        f'README [P] <https://github.com/Qiqigeww/HSS-IAD-Dataset> (Overview): "contains '
        f'{README_TOTAL:,} images of metallic-like industrial parts". No per-subclass counts, and '
        "it does not say whether foreground or masks are included, so a like-for-like comparison "
        "is impossible. Scope: plan figure = all 7 subclasses; ours = Casting 1-3.",
        "",
        f"**Impact**: assumed, not verified. The project uses Casting 1-3 only, measured above. "
        f"Whether the other subclasses hold the {sm['gap_to_plan_total']:,} extra images (or "
        "duplicates) was not checked; out of scope (plan 3.2).",
        "",
        "## (b) class3 foreground gap",
        "",
        "Rule: `train/good/X.jpg` has a foreground iff `DISthresh/good/X.png` exists.",
        "",
        "| class | train | with foreground | without | foreground with no train image |",
        "|---|---|---|---|---|",
    ]
    for c in CLASSES:
        x = sm["gap"][c]
        L.append(
            f"| {c} | {x['train']} | {x['with_foreground']} | {x['without_foreground']} | "
            f"{x['foreground_without_train_match']} |"
        )
    if g["without_foreground"]:
        L += [
            "",
            f"class3: {g['without_foreground']} train images have no foreground (names in "
            f"`class3_train_without_foreground.csv`), compared with the {g['with_foreground']} "
            "that have one:",
            "",
            *_profile_table(g),
            "",
            "Numbering: names are capture timestamps plus a `_a_b` suffix, not running numbers. "
            f"Sorted by name, with/without alternates in {g['runs_in_sorted_name_order']} runs "
            "(a block-wise cut would give very few), and both groups span the same time range. "
            f"Per timestamp (one capture event, several views): {g['stamps_all_with']} have only "
            f"foreground images, {g['stamps_all_without']} only none, {g['stamps_mixed']} a mix. "
            "File mtime is the download time (a few seconds for both groups) and there is no EXIF, "
            "so neither carries capture information. No mask is involved (masks exist only for "
            "test/defective). The timestamp split above covers "
            f"{g['stamps_all_with'] + g['stamps_all_without'] + g['stamps_mixed']} timestamps for "
            f"{g['train']} images (few images each); it was not tested against chance, so no "
            "rule is claimed. No other property here separates the two groups.",
        ]
    L += [
        "",
        "**Cause: not found** (an incomplete archive and a deliberate subset look the same).",
        "",
        "**Impact**: assumed none for the baseline, which trains on good images only and does "
        "not need foreground (README, plan 4.1). **Not verified**: the Dinomaly2 submodule is "
        "not in the repo, so whether it reads `DISthresh` is unchecked. A method needing "
        f"foreground masks would cover only {g['with_foreground']} of {g['train']} class3 train "
        "images. The split (task 8) works on real images and is unaffected.",
        "",
        "## Data-quality finding and proposed plan 14 entry (proposed, NOT applied)",
        "",
        f"Affected: {g['without_foreground']} of {g['train']} class3 train images lack a "
        "foreground file; class1 and class2 are complete. No duplicates or wrong-folder files "
        "were found by this task (duplicates: #6).",
        "",
        f'> Proposed: "Foreground (`DISthresh`) of Casting_class3 covers {g["with_foreground"]}/'
        f"{g['train']} train images [M]; cause unknown. The baseline does not use foreground "
        '[A]. Any method needing foreground masks treats class3 as incomplete and reports it."',
        "",
        "Plan 4.3 was not edited.",
        "",
    ]
    return "\n".join(L)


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
