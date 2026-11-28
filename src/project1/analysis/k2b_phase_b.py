"""K2b phase B runner: parity, the post-processing sweep, the freeze rule, CIs and panels (CPU).

    uv run python -m project1.analysis.k2b_phase_b --attempt 3 [--workers 6]

Reads one inference attempt of the K1 run written by ``modal_jobs/infer_groups.py`` (synced to
``runs/``), the earlier K1 attempts' ``scores.json`` (parity), the dev masks and the phase A
geometry. Writes ``reports/k2b/phase_b_results.json`` (numbers only) and, with ``--panels``, the
scratch panels to ``demo_out/k2b_panels/`` (never committed). Dev ids only (``assert_dev_only``);
no holdout file is opened. Every metric is from ``core.metrics``; CIs from ``core.stats`` and
``pipeline.compare.paired_diffs``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from project1.analysis import k2b_sweep as ks
from project1.analysis.defect_geometry import dev_region_table
from project1.core.config import load_config
from project1.core.contracts import assert_dev_only, read_scores
from project1.core.contracts.scores import SCORES_FILE
from project1.core.data import _split_samples, load_split, read_mask
from project1.core.metrics import (
    au_pro,
    fnr_at_fpr,
    i_auroc,
    label_regions,
    p_ap,
    pixel_threshold_at_fpr,
    recall_by_size_at_targets,
)
from project1.core.metrics.secondary import SIZE_BIN_EDGES
from project1.core.stats import CONFIDENCE_LEVEL, paired_bootstrap_diff
from project1.pipeline.inference import RUN_TOLERANCE, scores_for

RUN_ID = "k1b644-20261126T141828Z-h100-base"
P_AP_REPLICATES = 200  # plan section 14, 2026-11-25 (the reduced P-AP count, [A])
RECALL_REPLICATES = 2000  # core.stats.DEFAULT_N_REPLICATES
N_REGIONS_EXPECTED, N_DEFECTIVE_EXPECTED = 623, 54
OUT_JSON = Path("reports/k2b/phase_b_results.json")
GROUP_MAPS_FILE = "group_maps.npy"
GROUP_INDEX_FILE = "group_maps_index.json"


def load_attempt(runs_root: Path, attempt: int, config, split_path: Path, data_root: Path):
    from project1.pipeline import score_cell as sc

    inputs = sc.load_inputs(
        RUN_ID,
        attempt,
        config.aggregations,
        config=config,
        split_path=split_path,
        data_root=data_root,
        runs_root=runs_root,
    )
    directory = runs_root / "outputs" / RUN_ID / f"attempt-{attempt}"
    index = json.loads((directory / GROUP_INDEX_FILE).read_text(encoding="utf-8"))
    group_maps = np.load(directory / GROUP_MAPS_FILE)
    if index["image_ids"] != list(inputs.image_ids):
        raise ValueError("group map ids differ from the contract maps' ids")
    if index["channels"] != ["S1", "S2", "combined"]:
        raise ValueError(f"unexpected channels {index['channels']}")
    assert_dev_only(inputs.image_ids, split_path, source="k2b phase B ids")
    return inputs, group_maps


def parity(runs_root: Path, attempt: int, config, split_path: Path) -> dict:
    """Max |score difference| of this attempt against every earlier one, per aggregation."""
    from project1.core.config import config_hash

    kw = {"split": split_path, "config_hash": config_hash(config)}
    base = runs_root / "outputs" / RUN_ID
    new = read_scores(base / f"attempt-{attempt}" / SCORES_FILE, **kw)
    out = {}
    for earlier in range(1, attempt):
        old = read_scores(base / f"attempt-{earlier}" / SCORES_FILE, **kw)
        a = {r.image_id: r.scores for r in old.rows}
        b = {r.image_id: r.scores for r in new.rows}
        if a.keys() != b.keys():
            raise ValueError(f"attempt-{earlier} and attempt-{attempt} cover different images")
        out[f"attempt-{earlier}"] = {
            agg: max(abs(a[i][agg] - b[i][agg]) for i in a) for agg in config.aggregations
        }
    return out


def region_table(inputs, split_path: Path, data_root: Path) -> list[ks.GridRegion]:
    """Attributes of every 256-grid region, in image order then ``label_regions`` order."""
    rows = dev_region_table(data_root, split_path)
    by_id: dict[str, list[dict]] = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    samples = {s.id: s for s in _split_samples(data_root, load_split(split_path), "dev")}
    regions: list[ks.GridRegion] = []
    for i, image_id in enumerate(inputs.image_ids):
        if inputs.labels[i] == 0:
            continue
        native_labels, n_native = label_regions(read_mask(samples[image_id].mask_path))
        native_rows = sorted(by_id[image_id], key=lambda r: r["region"])
        if len(native_rows) != n_native:
            raise AssertionError(f"{image_id}: {len(native_rows)} rows, {n_native} regions")
        regions += ks.grid_regions_for_image(i, inputs.masks[i], native_labels, native_rows)
    n_def = int((inputs.labels == 1).sum())
    if len(regions) != N_REGIONS_EXPECTED or n_def != N_DEFECTIVE_EXPECTED:
        raise AssertionError(f"{len(regions)} regions / {n_def} defective images")
    return regions


def evaluate_maps(maps, inputs, config, regions, patch_size) -> dict:
    """Every point metric of one configuration (pixel metrics, pooled image metrics, recalls)."""
    good = inputs.labels == 0
    targets = list(config.recall_by_size.pixel_fpr_targets)
    fpr = config.fpr_targets[0]
    scores = scores_for(maps, config.aggregations)
    out = {
        "aupro_005": au_pro(maps, inputs.masks, 0.05),
        "aupro_030": au_pro(maps, inputs.masks, 0.30),
        "p_ap": p_ap(maps, inputs.masks),
        "image": {},
        "pixel": {},
    }
    for agg in config.aggregations:
        s = np.array([row[agg] for row in scores])
        out["image"][agg] = {
            "i_auroc": i_auroc(s, inputs.labels),
            "fnr": fnr_at_fpr(s, inputs.labels, fpr).fnr,
        }
    peaks = ks.region_peaks(maps, inputs.masks)
    for t, rs in zip(
        targets,
        recall_by_size_at_targets(maps, inputs.masks, targets, patch_size, SIZE_BIN_EDGES),
        strict=True,
    ):
        thr = pixel_threshold_at_fpr(maps[good], inputs.masks[good], t)
        if thr != rs.threshold:
            raise AssertionError("pixel thresholds disagree")
        ks.check_peaks_match_core(maps, inputs.masks, thr)
        groups = ks.recall_groups(peaks, regions, thr)
        out["pixel"][f"{t:g}"] = {
            "threshold": thr,
            "pixel_fpr": rs.pixel_fpr,
            "recall_by_size": [
                [g.low, g.high, g.n_detected, g.n_regions] for g in rs.recall_by_size.groups
            ],
            "groups": {k: list(v) for k, v in groups.items()},
        }
        if groups["all"][1] != N_REGIONS_EXPECTED:
            raise AssertionError(f"recall denominator {groups['all'][1]}")
    return out


def recall_ci(maps_a, maps_b, inputs, regions, target: float, keys: list[str]) -> dict:
    """Paired bootstrap of region recall (A - B) per key, threshold recomputed per replicate."""
    peaks = (ks.region_peaks(maps_a, inputs.masks), ks.region_peaks(maps_b, inputs.masks))
    stacks = (maps_a, maps_b)
    labels = inputs.labels
    cache: dict[tuple[int, bytes], float] = {}

    def threshold(which: int, sel: np.ndarray) -> float:
        key = (which, sel.tobytes())
        if key not in cache:
            g = sel[labels[sel] == 0]
            cache[key] = pixel_threshold_at_fpr(stacks[which][g], inputs.masks[g], target)
        return cache[key]

    out = {}
    n = len(labels)
    for key in keys:

        def metric(data, _y, key=key):
            sel, which = data[0], int(data[1][0])
            groups = ks.recall_groups(peaks[which], regions, threshold(which, sel), sel)
            det, tot = groups.get(key, (0, 0))  # no region of this group in the resample: NaN
            return det / tot if tot else float("nan")

        d = paired_bootstrap_diff(
            metric,
            (np.arange(n), np.zeros(n, int)),
            (np.arange(n), np.ones(n, int)),
            labels,
            n_replicates=RECALL_REPLICATES,
            seed=0,
        )
        out[key] = d
    return out


def _ci(c) -> dict:
    return {
        "estimate": c.estimate,
        "lower": c.lower,
        "upper": c.upper,
        "n_replicates": c.n_replicates,
        "n_undefined": c.n_undefined,
    }


def _pair(d) -> dict:
    return {"a": _ci(d.a), "b": _ci(d.b), "diff": _ci(d.diff)}


def run(args) -> dict:
    from project1.pipeline import compare as cmp
    from project1.pipeline import score_cell as sc

    t0 = time.time()
    config = load_config(args.config)
    inputs, group_maps = load_attempt(args.runs_root, args.attempt, config, args.split, args.data)
    res = int(inputs.resolution)
    patch_size = sc.recall_patch_size(config)
    result: dict = {
        "run_id": RUN_ID,
        "attempt": args.attempt,
        "resolution": res,
        "token_grid": int(group_maps.shape[-1]),
        "n_images": len(inputs.image_ids),
        "n_defective": int((inputs.labels == 1).sum()),
        "run_tolerance": RUN_TOLERANCE,
    }
    result["parity_scores"] = parity(args.runs_root, args.attempt, config, args.split)

    # offline reproduction of the stored default maps from the token-grid maps
    default = ks.postprocess(group_maps, res, "mean", None)
    mean_tok = np.abs((group_maps[:, 0] + group_maps[:, 1]) / 2 - group_maps[:, 2]).max()
    stored_scores = scores_for(inputs.maps, config.aggregations)
    offline_scores = scores_for(default, config.aggregations)
    result["offline_reproduction"] = {
        "max_abs_map_diff": float(np.abs(default - inputs.maps).max()),
        "max_abs_score_diff": {
            a: max(abs(x[a] - y[a]) for x, y in zip(stored_scores, offline_scores, strict=True))
            for a in config.aggregations
        },
        "combined_vs_mean_of_groups_token_grid": float(mean_tok),
    }

    regions = region_table(inputs, args.split, args.data)
    result["region_counts"] = {
        "grid_regions": len(regions),
        "by_type": {t: sum(r.region_type == t for r in regions) for t in ks.REGION_TYPES},
        "under_half_patch_644": sum(r.width < ks.HALF_PATCH_644_PX for r in regions),
        "by_width": {
            b: sum(ks.width_bucket(r.width) == b for r in regions) for b in ks.WIDTH_BUCKETS
        },
        "native_regions": 625,
        "native_lost_at_256": 1,
    }

    # reference row: the stored K1 default maps (exact adapter path); sweep cells offline
    cells = [
        {
            "fusion": "mean",
            "sigma": None,
            "row": "K1 default",
            **evaluate_maps(inputs.maps, inputs, config, regions, patch_size),
        }
    ]
    sweep_maps = {}
    for fusion in ks.FUSIONS:
        for sigma in ks.SIGMAS_PATCH:
            maps = ks.postprocess(group_maps, res, fusion, sigma)
            sweep_maps[(fusion, sigma)] = maps
            cells.append(
                {
                    "fusion": fusion,
                    "sigma": sigma,
                    "row": "sweep",
                    **evaluate_maps(maps, inputs, config, regions, patch_size),
                }
            )
            print(f"{fusion:>4} sigma {sigma:<4}: AU-PRO@0.05 {cells[-1]['aupro_005']:.4f}")
    result["cells"] = cells
    winner = ks.choose([c for c in cells if c["row"] == "sweep"])
    result["winner"] = {
        "fusion": winner["fusion"],
        "sigma": winner["sigma"],
        "dof": ks.dof(winner["fusion"], winner["sigma"]),
    }
    print(f"winner: fusion {winner['fusion']}, sigma {winner['sigma']} patch")

    # CIs: winner (A) vs K1 default (B), paired on the same images
    wmaps = sweep_maps[(winner["fusion"], winner["sigma"])]
    side_w = cmp.Side(
        {
            a: np.array([r[a] for r in scores_for(wmaps, config.aggregations)])
            for a in config.aggregations
        },
        wmaps,
        inputs.masks,
    )
    side_d = cmp.Side(inputs.scores, inputs.maps, inputs.masks)
    co = cmp.paired_diffs(
        cmp.specs_from_config(config),
        side_w,
        side_d,
        inputs.labels,
        seed=sc.BOOTSTRAP_SEED,
        workers=args.workers,
    )
    result["ci_coprimary"] = [
        {"metric": s.name, "aggregation": s.aggregation, **_pair(d)} for s, d in co.items()
    ]
    pap = paired_bootstrap_diff(
        lambda d, _y: p_ap(d[0], d[1]),
        (wmaps, inputs.masks),
        (inputs.maps, inputs.masks),
        inputs.labels,
        n_replicates=P_AP_REPLICATES,
        seed=sc.BOOTSTRAP_SEED,
    )
    result["ci_p_ap"] = {"n_replicates": P_AP_REPLICATES, **_pair(pap)}
    keys = ["all", "half_patch_644:under", "half_patch_644:over"] + [
        f"type:{t}" for t in ks.REGION_TYPES
    ]
    result["ci_recall"] = {}
    for t in config.recall_by_size.pixel_fpr_targets:
        rc = recall_ci(wmaps, inputs.maps, inputs, regions, t, keys)
        result["ci_recall"][f"{t:g}"] = {k: _pair(v) for k, v in rc.items()}
    result["confidence_level"] = CONFIDENCE_LEVEL
    result["seconds"] = time.time() - t0
    if args.panels:
        result["panels"] = panels(inputs, group_maps, args)
    return result


# ------------------------------------------------------------------------------------------------
# panels (written to demo_out/, never committed)
# ------------------------------------------------------------------------------------------------

_ANCHORS = np.array(
    [
        [0, 0, 4],
        [40, 11, 84],
        [101, 21, 110],
        [159, 42, 99],
        [212, 72, 66],
        [245, 125, 21],
        [250, 193, 39],
        [252, 255, 164],
    ],
    dtype=np.float64,
)  # inferno-like ramp


def colorize(x: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    t = np.clip((x - vmin) / (vmax - vmin), 0, 1) * (len(_ANCHORS) - 1)
    i = np.minimum(np.floor(t).astype(int), len(_ANCHORS) - 2)
    f = (t - i)[..., None]
    return ((1 - f) * _ANCHORS[i] + f * _ANCHORS[i + 1]).astype(np.uint8)


def panels(inputs, group_maps, args) -> list[dict]:
    from PIL import Image, ImageDraw

    rows = dev_region_table(args.data, args.split)
    scratches = sorted(
        (r for r in rows if ks.native_type(r) == ks.TYPE_SCRATCH),
        key=lambda r: -r["elongation"],
    )[:6]
    samples = {s.id: s for s in _split_samples(args.data, load_split(args.split), "dev")}
    pos = {i: k for k, i in enumerate(inputs.image_ids)}
    # one fixed colour scale per map type: 1st / 99.9th percentile over all dev token maps
    scales = [tuple(np.percentile(group_maps[:, c], [1, 99.9])) for c in range(3)]
    out_dir = args.panel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    info = []
    for n, r in enumerate(scratches, 1):
        s = samples[r["id"]]
        with Image.open(s.path) as im:
            rgb = np.asarray(im.convert("RGB"))
        native = rgb.shape[0]
        labels, _ = label_regions(read_mask(s.mask_path))
        region = labels == r["region"] + 1
        ys, xs = np.nonzero(region)
        side = max(160, int(1.6 * max(np.ptp(ys), np.ptp(xs))))
        cy, cx = int(ys.mean()), int(xs.mean())
        y0 = int(np.clip(cy - side // 2, 0, native - side))
        x0 = int(np.clip(cx - side // 2, 0, native - side))
        crop = (slice(y0, y0 + side), slice(x0, x0 + side))
        reg = region[crop]
        edge = reg & ~(
            np.roll(reg, 1, 0) & np.roll(reg, -1, 0) & np.roll(reg, 1, 1) & np.roll(reg, -1, 1)
        )
        tiles = [rgb[crop].copy()]
        gt = rgb[crop].copy()
        gt[edge] = (0, 255, 0)
        tiles.append(gt)
        w = ks.bilinear_matrix(group_maps.shape[-1], native, True)
        for c in range(3):
            big = w @ group_maps[pos[r["id"]], c].astype(np.float64) @ w.T
            t = colorize(big[crop], *scales[c])
            t[edge] = (0, 255, 0)
            tiles.append(t)
        tiles = [
            np.asarray(Image.fromarray(t).resize((256, 256), Image.Resampling.NEAREST))
            for t in tiles
        ]
        strip = Image.fromarray(np.concatenate(tiles, axis=1))
        canvas = Image.new("RGB", (strip.width, strip.height + 18), (255, 255, 255))
        canvas.paste(strip, (0, 18))
        ImageDraw.Draw(canvas).text(
            (4, 3),
            f"#{n} {r['id'].split('/')[-1]} region {r['region']}  elong {r['elongation']:.1f} "
            f"width {r['width']:.1f}px | input | GT | S1 | S2 | combined (mean)",
            fill=(0, 0, 0),
        )
        path = out_dir / f"scratch_{n}.png"
        canvas.save(path)
        k = pos[r["id"]]
        peak = [
            float((w @ group_maps[k, c].astype(np.float64) @ w.T)[region].max()) for c in range(3)
        ]
        pct = [
            float((group_maps[inputs.labels == 0, c] < p).mean())
            for c, p in zip(range(3), peak, strict=True)
        ]
        info.append(
            {
                "panel": str(path),
                "id": r["id"],
                "region": r["region"],
                "elongation": r["elongation"],
                "width": r["width"],
                "length": r["length"],
                "peak_S1_S2_combined": peak,
                "peak_percentile_in_good_token_maps_S1_S2_combined": pct,
            }
        )
    info.append({"colour_scales_S1_S2_combined": scales})
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--panels", action="store_true")
    ap.add_argument("--panel-dir", type=Path, default=Path("demo_out/k2b_panels"))
    ap.add_argument("--config", type=Path, default=Path("configs/round0.yaml"))
    ap.add_argument("--split", type=Path, default=Path("split.json"))
    ap.add_argument("--data", type=Path, default=Path("HSS-IAD"))
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({result['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
