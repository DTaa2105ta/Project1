"""Count the mask regions that disappear on a coarser grid (plan section 14, 2026-11-25).

Decision this module serves: on which grid are the pixel metrics (AU-PRO, P-AP, recall by size)
evaluated? The rule below was fixed and pushed before any dataset file was read; it is never
changed after the result is seen.

Fixed rule
----------
* Maps: upstream post-processing (bilinear to 256x256, then a Gaussian 5x5 with sigma 4) at all
  three resolutions; image scores are computed on that grid.
* Grid test, on **dev defective images only** (ids from ``split.json``): label the regions of the
  native mask with :func:`project1.metrics.regions.label_regions` (8-connectivity); a region is
  **lost at grid G** if :func:`project1.data.resize_mask` of that region alone, at G, has no
  positive pixel.
* Verdict [A]: the pixel metrics use the 256 grid iff, at ``G = 256``, the lost regions are at most
  1% of all dev regions (``lost * 100 <= total``, the boundary counts as passing; integer
  arithmetic, no float rounding) **and** no image loses all of its regions. Otherwise the maps are
  upsampled bilinearly to the native 1024 grid and compared with the native masks. ``G = 392`` is
  reported for information only and never enters the verdict.
* Recall by size is grouped in 392 px patch units: ``patch_size = 14 * G_eval / 392``.
* If the verdict is 1024, P-AP uses 200 bootstrap replicates [A]; AU-PRO is unchanged.

Conventions: a defective image whose native mask has no positive pixel has 0 regions; it is
counted in ``n_images_without_region`` and cannot "lose all its regions". The verdict needs at
least one region. Only names and masks of the ``dev`` entries of ``split.json`` are read; this
module has no code path to the holdout. Everything in the report is derived from the masks and
the split file (no timestamp, no absolute path), so a rerun is byte-identical.

Run::

    uv run python -m project1.mask_loss HSS-IAD split.json reports/mask_loss/report.md
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from project1.core.data import _split_samples, load_split, read_mask, resize_mask
from project1.core.metrics.regions import label_regions

DECISIVE_GRID = 256  # the grid of the verdict
INFO_GRID = 392  # reported for information only
NATIVE_GRID = 1024  # the grid used if the verdict is "native"
GRIDS = (DECISIVE_GRID, INFO_GRID)
MAX_LOST_PERCENT = 1  # at most 1% of all dev regions may be lost at DECISIVE_GRID
PATCH_BASE_GRID = 392  # recall-by-size patch units: 14 * G_eval / 392
BOOTSTRAP_REPLICATES_IF_NATIVE = 200  # [A] P-AP replicates if the verdict is the native grid


@dataclass(frozen=True)
class ImageLoss:
    """Regions of one dev defective image and which of them vanish at each grid."""

    image_id: str
    class_name: str
    areas: tuple[int, ...]  # native pixel count of each region, in label order
    lost: dict[int, tuple[bool, ...]]  # grid -> one flag per region

    @property
    def n_regions(self) -> int:
        return len(self.areas)

    def n_lost(self, grid: int) -> int:
        return sum(self.lost[grid])

    def loses_all(self, grid: int) -> bool:
        """True if the image has at least one region and every region is lost at ``grid``."""
        return self.n_regions > 0 and self.n_lost(grid) == self.n_regions


def image_loss(
    image_id: str, class_name: str, mask: np.ndarray, grids: Sequence[int] = GRIDS
) -> ImageLoss:
    """Label the regions of the native ``mask`` and test each one alone at every grid."""
    labels, count = label_regions(mask)
    areas = tuple(int(a) for a in np.bincount(labels.ravel(), minlength=count + 1)[1:])
    lost: dict[int, list[bool]] = {g: [] for g in grids}
    for k in range(1, count + 1):
        region = labels == k
        for g in grids:
            lost[g].append(not resize_mask(region, g).any())
    return ImageLoss(image_id, class_name, areas, {g: tuple(v) for g, v in lost.items()})


@dataclass(frozen=True)
class Summary:
    """Counts of a set of images (one class or all classes)."""

    n_images: int
    n_images_without_region: int
    n_regions: int
    n_lost: dict[int, int]
    n_images_losing_all: dict[int, int]
    lost_areas: dict[int, tuple[int, ...]]  # native areas of the lost regions, ascending


def summarize(images: Iterable[ImageLoss], grids: Sequence[int] = GRIDS) -> Summary:
    imgs = list(images)
    return Summary(
        n_images=len(imgs),
        n_images_without_region=sum(i.n_regions == 0 for i in imgs),
        n_regions=sum(i.n_regions for i in imgs),
        n_lost={g: sum(i.n_lost(g) for i in imgs) for g in grids},
        n_images_losing_all={g: sum(i.loses_all(g) for i in imgs) for g in grids},
        lost_areas={
            g: tuple(
                sorted(a for i in imgs for a, lost in zip(i.areas, i.lost[g], strict=True) if lost)
            )
            for g in grids
        },
    )


@dataclass(frozen=True)
class Verdict:
    grid: int  # DECISIVE_GRID or NATIVE_GRID
    n_regions: int
    n_lost: int
    lost_within_limit: bool
    n_images_losing_all: int
    reason: str


def decide(images: Iterable[ImageLoss]) -> Verdict:
    """Apply the verdict rule at ``DECISIVE_GRID`` (see the module docstring)."""
    pooled = summarize(images, (DECISIVE_GRID,))
    if pooled.n_regions == 0:
        raise ValueError("no region in the dev masks: the verdict is undefined")
    lost = pooled.n_lost[DECISIVE_GRID]
    all_lost = pooled.n_images_losing_all[DECISIVE_GRID]
    within = lost * 100 <= pooled.n_regions * MAX_LOST_PERCENT
    if within and all_lost == 0:
        grid = DECISIVE_GRID
        reason = (
            f"{lost} of {pooled.n_regions} regions are lost at {DECISIVE_GRID} (limit "
            f"{MAX_LOST_PERCENT}%) and no image loses all its regions"
        )
    else:
        grid = NATIVE_GRID
        parts = []
        if not within:
            parts.append(
                f"{lost} of {pooled.n_regions} regions are lost at {DECISIVE_GRID} "
                f"(limit {MAX_LOST_PERCENT}%)"
            )
        if all_lost:
            parts.append(f"{all_lost} image(s) lose all their regions at {DECISIVE_GRID}")
        reason = "; ".join(parts)
    return Verdict(grid, pooled.n_regions, lost, within, all_lost, reason)


def load_dev_defective(root: str | Path, split_file: str | Path) -> list[ImageLoss]:
    """Read the native masks of the **dev defective** entries of ``split.json`` and test them.

    The split file is verified (sha256). Holdout entries are skipped before any file is looked
    up, and no image file is opened, only masks.
    """
    doc = load_split(split_file)
    samples = [s for s in _split_samples(Path(root), doc, "dev") if s.mask_path is not None]
    samples.sort(key=lambda s: s.id)
    return [image_loss(s.id, s.class_name, read_mask(s.mask_path)) for s in samples]


def _areas(values: Sequence[int]) -> str:
    return ", ".join(str(v) for v in values) if values else "none"


def render_report(images: Sequence[ImageLoss], split_sha256: str) -> str:
    """Markdown report from the per-image results; deterministic."""
    classes = sorted({i.class_name for i in images})
    pooled = summarize(images)
    verdict = decide(images)
    lines = [
        "# Mask loss on the evaluation grid (plan section 14, 2026-11-25)",
        "",
        "<!-- Generated by `uv run python -m project1.mask_loss HSS-IAD split.json "
        "reports/mask_loss/report.md`; do not edit by hand. -->",
        "",
        "Labels: [M] our measurement, [A] assumption. Only the dev defective images of "
        f"`split.json` (sha256 `{split_sha256}`) were read, and only their masks; the holdout "
        "was not opened.",
        "",
        "## Rule (fixed before any dataset file was read)",
        "",
        "- A region of the native mask (8-connectivity) is **lost at grid G** if "
        "`project1.data.resize_mask` of that region alone at G has no positive pixel.",
        f"- Verdict [A]: the pixel metrics use the {DECISIVE_GRID} grid iff the lost regions at "
        f"{DECISIVE_GRID} are at most {MAX_LOST_PERCENT}% of all dev regions and no image loses "
        f"all its regions; otherwise the maps are upsampled bilinearly to {NATIVE_GRID} and "
        f"compared with the native masks. G = {INFO_GRID} is for information only.",
        "",
        "## Counts [M]",
        "",
        "| scope | images | images without region | regions | "
        + " | ".join(f"lost at {g} | images losing all at {g}" for g in GRIDS)
        + " |",
        "|---|---|---|---|" + "---|---|" * len(GRIDS),
    ]
    for name, summ in [(c, summarize(i for i in images if i.class_name == c)) for c in classes] + [
        ("pooled", pooled)
    ]:
        cells = " | ".join(f"{summ.n_lost[g]} | {summ.n_images_losing_all[g]}" for g in GRIDS)
        lines.append(
            f"| {name} | {summ.n_images} | {summ.n_images_without_region} | {summ.n_regions} | "
            f"{cells} |"
        )
    lines += ["", "## Native areas of the lost regions [M]", ""]
    lines += ["Pixels of the native mask, ascending.", ""]
    for g in GRIDS:
        lines.append(f"- lost at {g}: {_areas(pooled.lost_areas[g])}")
    lines += [
        "",
        "## Verdict",
        "",
        f"- Lost at {DECISIVE_GRID}: {verdict.n_lost} of {verdict.n_regions} regions "
        f"({100 * verdict.n_lost / verdict.n_regions:.2f}%); limit {MAX_LOST_PERCENT}%: "
        f"{'within' if verdict.lost_within_limit else 'EXCEEDED'}.",
        f"- Images losing all their regions at {DECISIVE_GRID}: {verdict.n_images_losing_all}.",
        f"- **Pixel evaluation grid: {verdict.grid}** ({verdict.reason}).",
        f"- Recall by size: patch units of `patch_size = 14 * {verdict.grid} / {PATCH_BASE_GRID}` "
        f"= {14 * verdict.grid / PATCH_BASE_GRID:g} px on the evaluation grid.",
        "- P-AP bootstrap replicates: "
        + (
            f"{BOOTSTRAP_REPLICATES_IF_NATIVE} [A] (the verdict is {NATIVE_GRID}); "
            "AU-PRO unchanged."
            if verdict.grid == NATIVE_GRID
            else "as the config (the verdict is the 256 grid)."
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        print("usage: python -m project1.mask_loss <dataset_root> <split.json> <report.md>")
        return 2
    root, split_file, report = args
    doc = load_split(split_file)
    images = load_dev_defective(root, split_file)
    text = render_report(images, doc["sha256"])
    out = Path(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    verdict = decide(images)
    print(f"wrote {out}; dev defective images {len(images)}; grid verdict {verdict.grid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
