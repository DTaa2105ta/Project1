"""K2b phase C runner: A0 vs the trained arms with the frozen S1 sigma-0 maps (CPU).

    uv run python -m project1.analysis.k2b_phase_c --arm A2m=<run-id>:<attempt> [--arm ...]

Rows (``_docs/kaizen/k2b.md`` Amendment 2, ``_docs/kaizen/k2b_frozen.md``):

* **A0** = K1 (``k1b644-20261126T141828Z-h100-base``, multi-class 644) from the token-grid group
  maps of phase B attempt 3, frozen map path (S1 only, sigma 0).
* each **arm** from its own inference attempt (``modal_jobs/infer_groups.py``), the same frozen
  map path: full-frame arms through ``k2b_sweep.postprocess`` at their input size, tiled arms
  (``crop`` in the group-map index) through ``k2b_sweep.postprocess_tiled`` (mean over covering
  tiles at the native size, ``R_eff`` = native).
* **K1 default** (reference, outside the selection): the stored default maps of attempt 3.

Every metric is from ``core.metrics``; CIs from ``core.stats`` / ``pipeline.compare`` (paired on
the same 95 dev images). The selection rule of k2b.md section 4 is :func:`selection_verdict`.
Writes ``reports/k2b/phase_c_results.json`` and ``reports/k2b/phase_c_metrics.csv`` (numbers
only); ``--panels`` writes PNGs to ``demo_out/k2b_phase_c/`` (never committed); ``--mlflow`` logs
one ``metrics`` run per row and aggregation, tagged ``experiment``, ``arm``, ``backbone``.
Dev ids only (``assert_dev_only``); no holdout file is opened.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from project1.analysis import k2b_sweep as ks
from project1.analysis.k2b_phase_b import (
    GROUP_INDEX_FILE,
    GROUP_MAPS_FILE,
    N_DEFECTIVE_EXPECTED,
    N_REGIONS_EXPECTED,
    P_AP_REPLICATES,
    _ci,
    _pair,
    colorize,
    evaluate_maps,
    recall_ci,
    region_table,
)
from project1.core.config import load_config
from project1.core.contracts import assert_dev_only
from project1.core.data import _split_samples, load_split, read_mask
from project1.core.metrics import au_pro, fnr_at_fpr, i_auroc, label_regions, p_ap
from project1.core.metrics.secondary import SIZE_BIN_EDGES
from project1.core.stats import CONFIDENCE_LEVEL, paired_bootstrap_diff
from project1.pipeline.inference import scores_for

A0_RUN_ID = "k1b644-20261126T141828Z-h100-base"
A0_ATTEMPT = 3
FROZEN_FUSION, FROZEN_SIGMA = "S1", 0.0  # _docs/kaizen/k2b_frozen.md
BACKBONE = "dinov2reg_vit_base_14"
OUT_JSON = Path("reports/k2b/phase_c_results.json")
OUT_CSV = Path("reports/k2b/phase_c_metrics.csv")
ROW_A0, ROW_REF = "A0", "K1 default"
SIZE_KEYS = [f"size:{b}" for b in ("<1", "1-2", "2-4", ">=4")]


# ------------------------------------------------------------------------------------------------
# selection rule (k2b.md section 4), pure
# ------------------------------------------------------------------------------------------------


def selection_verdict(
    diffs: Mapping[str, Mapping[str, float]], aggregations: Sequence[str]
) -> dict:
    """The pre-registered rule for one arm X against A0 (paired diffs X - A0, 95% CIs).

    ``diffs`` maps ``"AU-PRO@0.05"``, ``"AU-PRO@0.30"``, ``"I-AUROC/<agg>"`` and
    ``"FNR/<agg>"`` to ``{"estimate", "lower", "upper"}``. Evidence of improvement iff the
    AU-PRO@0.05 CI excludes 0 on the positive side (``lower > 0``) and no material regression:
    a CI that excludes 0 in the harmful direction (I-AUROC or AU-PRO@0.30 ``upper < 0``, FNR
    ``lower > 0``) at any pooling. A CI touching 0 does not exclude it.
    """
    target = diffs["AU-PRO@0.05"]
    regressions = []
    if diffs["AU-PRO@0.30"]["upper"] < 0:
        regressions.append("AU-PRO@0.30")
    for agg in aggregations:
        if diffs[f"I-AUROC/{agg}"]["upper"] < 0:
            regressions.append(f"I-AUROC/{agg}")
        if diffs[f"FNR/{agg}"]["lower"] > 0:
            regressions.append(f"FNR/{agg}")
    target_ok = target["lower"] > 0
    return {
        "target_ci_excludes_0_positive": target_ok,
        "material_regressions": regressions,
        "evidence_of_improvement": bool(target_ok and not regressions),
        "aupro_005_diff": dict(target),
    }


def choose_arm(verdicts: Mapping[str, dict]) -> str | None:
    """The kept arm: among passing arms, the larger AU-PRO@0.05 point difference (``None`` if no
    arm passes). The A1 - A2 CI / cost tie-break of section 4 is applied by the caller when two
    arms pass (it needs the maps)."""
    passing = {k: v for k, v in verdicts.items() if v["evidence_of_improvement"]}
    if not passing:
        return None
    return max(passing, key=lambda k: passing[k]["aupro_005_diff"]["estimate"])


# ------------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------------


def load_attempt(runs_root: Path, run_id: str, attempt: int, config, split_path, data_root):
    from project1.pipeline import score_cell as sc

    inputs = sc.load_inputs(
        run_id,
        attempt,
        config.aggregations,
        config=config,
        split_path=split_path,
        data_root=data_root,
        runs_root=runs_root,
    )
    directory = runs_root / "outputs" / run_id / f"attempt-{attempt}"
    index = json.loads((directory / GROUP_INDEX_FILE).read_text(encoding="utf-8"))
    group_maps = np.load(directory / GROUP_MAPS_FILE)
    if index["image_ids"] != list(inputs.image_ids):
        raise ValueError(f"{run_id}: group map ids differ from the contract maps' ids")
    if index["channels"] != ["S1", "S2", "combined"]:
        raise ValueError(f"{run_id}: unexpected channels {index['channels']}")
    assert_dev_only(inputs.image_ids, split_path, source=f"k2b phase C {run_id}")
    return inputs, group_maps, index


def frozen_maps(group_maps: np.ndarray, index: dict, resolution: int) -> np.ndarray:
    """The frozen map path (S1 only, sigma 0) of one attempt."""
    if index.get("crop"):
        return ks.postprocess_tiled(
            group_maps,
            index["tiles"],
            int(index["crop"]),
            int(index["native"]),
            FROZEN_FUSION,
            FROZEN_SIGMA,
        )
    return ks.postprocess(group_maps, resolution, FROZEN_FUSION, FROZEN_SIGMA)


def default_maps(group_maps: np.ndarray, index: dict, resolution: int) -> np.ndarray:
    """Offline reproduction of the job's stored default maps (mean, upstream 5 x 5 blur)."""
    if index.get("crop"):
        return ks.postprocess_tiled(
            group_maps, index["tiles"], int(index["crop"]), int(index["native"]), "mean", None
        )
    return ks.postprocess(group_maps, resolution, "mean", None)


def with_size_bins(regions, masks: np.ndarray, patch_size: float) -> list:
    """Add the recall-by-size group (area in patches at the round-0 recall patch) to each region."""
    out = []
    areas: dict[int, np.ndarray] = {}
    for r in regions:
        if r.image not in areas:
            labels, count = label_regions(masks[r.image])
            areas[r.image] = np.bincount(labels.ravel(), minlength=count + 1)
        area = float(areas[r.image][r.label])
        out.append(
            dataclasses.replace(r, size_bin=ks.size_bin_label(area, patch_size, SIZE_BIN_EDGES))
        )
    return out


# ------------------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------------------


def per_class(maps, inputs, config, regions, threshold_005: float) -> dict:
    """Descriptive per-class point metrics (no CI; Amendment 2 (d))."""
    out = {}
    fpr = config.fpr_targets[0]
    peaks = ks.region_peaks(maps, inputs.masks)
    scores = scores_for(maps, config.aggregations)
    for cls in sorted(set(inputs.classes.tolist())):
        idx = np.flatnonzero(inputs.classes == cls)
        y = inputs.labels[idx]
        row = {
            "n_good": int((y == 0).sum()),
            "n_defective": int((y == 1).sum()),
            "aupro_005": au_pro(maps[idx], inputs.masks[idx], 0.05),
            "aupro_030": au_pro(maps[idx], inputs.masks[idx], 0.30),
            "image": {},
        }
        for agg in config.aggregations:
            s = np.array([scores[i][agg] for i in idx])
            row["image"][agg] = {
                "i_auroc": i_auroc(s, y),
                "fnr": fnr_at_fpr(s, y, fpr).fnr,
            }
        det, tot = ks.recall_groups(peaks, regions, threshold_005, idx)["all"]
        row["recall_all_at_pooled_pixel_fpr_0.05"] = [det, tot]
        out[cls] = row
    return out


def coprimary_diffs(maps_x, maps_a0, inputs, config, workers: int) -> tuple[list, dict]:
    """Paired co-primary CIs of X - A0 (every pooling) and the dict the selection rule reads."""
    from project1.pipeline import compare as cmp
    from project1.pipeline import score_cell as sc

    def side(maps):
        sc_ = scores_for(maps, config.aggregations)
        return cmp.Side(
            {a: np.array([r[a] for r in sc_]) for a in config.aggregations}, maps, inputs.masks
        )

    co = cmp.paired_diffs(
        cmp.specs_from_config(config),
        side(maps_x),
        side(maps_a0),
        inputs.labels,
        seed=sc.BOOTSTRAP_SEED,
        workers=workers,
    )
    rows, rule = [], {}
    for s, d in co.items():
        rows.append({"metric": s.name, "aggregation": s.aggregation, **_pair(d)})
        diff = {"estimate": d.diff.estimate, "lower": d.diff.lower, "upper": d.diff.upper}
        if s.kind == cmp.KIND_AU_PRO:
            rule[s.name] = diff  # "AU-PRO@0.05", "AU-PRO@0.30"
        elif s.kind == cmp.KIND_I_AUROC:
            rule[f"I-AUROC/{s.aggregation}"] = diff
        elif s.kind == cmp.KIND_FNR:
            rule[f"FNR/{s.aggregation}"] = diff
    return rows, rule


def pap_diff(maps_x, maps_a0, inputs) -> dict:
    from project1.pipeline import score_cell as sc

    d = paired_bootstrap_diff(
        lambda data, _y: p_ap(data[0], data[1]),
        (maps_x, inputs.masks),
        (maps_a0, inputs.masks),
        inputs.labels,
        n_replicates=P_AP_REPLICATES,
        seed=sc.BOOTSTRAP_SEED,
    )
    return {"n_replicates": P_AP_REPLICATES, **_pair(d)}


def compare_to_a0(maps_x, maps_a0, inputs, config, regions, keys, workers: int) -> dict:
    """Every paired CI of X - A0 (co-primary, P-AP, region recall) and the selection verdict."""
    rows, rule = coprimary_diffs(maps_x, maps_a0, inputs, config, workers)
    entry = {"coprimary": rows, "p_ap": pap_diff(maps_x, maps_a0, inputs), "recall": {}}
    for t in config.recall_by_size.pixel_fpr_targets:
        rc = recall_ci(maps_x, maps_a0, inputs, regions, t, keys)
        entry["recall"][f"{t:g}"] = {k: _pair(v) for k, v in rc.items()}
    entry["selection"] = selection_verdict(rule, config.aggregations)
    return entry


def recall_keys() -> list[str]:
    return (
        ["all", "half_patch_644:under", "half_patch_644:over"]
        + [f"type:{t}" for t in ks.REGION_TYPES]
        + SIZE_KEYS
        + [f"width:{b}" for b in ks.WIDTH_BUCKETS if b not in ("[0,4)", "[64,inf)")]
    )


def present_keys(regions, n_images: int) -> list[str]:
    """The groups of :func:`recall_keys` that hold at least one region (a CI of an empty group is
    undefined). Groups with no region are reported as 0/0 in the point counts; no region is
    dropped: every region is in ``all``."""
    peaks = [np.zeros(0)] * n_images
    for r in regions:
        peaks[r.image] = np.zeros(max(len(peaks[r.image]), r.label))
    counts = ks.recall_groups(peaks, regions, 1.0)
    return [k for k in recall_keys() if counts.get(k, (0, 0))[1] > 0]


# ------------------------------------------------------------------------------------------------
# run
# ------------------------------------------------------------------------------------------------


def parse_arm(text: str) -> tuple[str, str, int]:
    name, _, rest = text.partition("=")
    run_id, _, attempt = rest.rpartition(":")
    if not name or not run_id or not attempt.isdigit():
        raise argparse.ArgumentTypeError(f"--arm must be NAME=RUN_ID:ATTEMPT, got {text!r}")
    return name, run_id, int(attempt)


def run(args) -> tuple[dict, dict]:
    from project1.pipeline import score_cell as sc

    t0 = time.time()
    config = load_config(args.config)
    patch_size = sc.recall_patch_size(config)
    a0_inputs, a0_groups, a0_index = load_attempt(
        args.runs_root, A0_RUN_ID, A0_ATTEMPT, config, args.split, args.data
    )
    regions = with_size_bins(
        region_table(a0_inputs, args.split, args.data), a0_inputs.masks, patch_size
    )
    if len(regions) != N_REGIONS_EXPECTED:
        raise AssertionError(f"{len(regions)} regions")
    maps: dict[str, np.ndarray] = {
        ROW_A0: frozen_maps(a0_groups, a0_index, int(a0_inputs.resolution))
    }
    meta: dict[str, dict] = {
        ROW_A0: {
            "run_id": A0_RUN_ID,
            "attempt": A0_ATTEMPT,
            "resolution": int(a0_inputs.resolution),
            "token_grid": int(a0_groups.shape[-1]),
            "map_path": "S1 only, sigma 0 (frozen)",
            "training_seed": a0_inputs.training_seed,
            "submodule_commit": a0_inputs.submodule_commit,
        }
    }
    for name, run_id, attempt in args.arm:
        inputs, groups, index = load_attempt(
            args.runs_root, run_id, attempt, config, args.split, args.data
        )
        if list(inputs.image_ids) != list(a0_inputs.image_ids):
            raise AssertionError(f"{name}: dev image order differs from A0")
        if not np.array_equal(inputs.masks, a0_inputs.masks):
            raise AssertionError(f"{name}: masks differ from A0")
        res = int(inputs.resolution)
        repro = default_maps(groups, index, res)
        maps[name] = frozen_maps(groups, index, res)
        meta[name] = {
            "run_id": run_id,
            "attempt": attempt,
            "resolution": res,
            "token_grid": int(groups.shape[-1]),
            "crop": index.get("crop"),
            "tiles": index.get("tiles"),
            "native": index.get("native"),
            "attn_impl": index.get("attn_impl"),
            "map_path": "S1 only, sigma 0 (frozen)",
            "training_seed": inputs.training_seed,
            "submodule_commit": inputs.submodule_commit,
            "offline_reproduction_of_stored_default_maps_max_abs_diff": float(
                np.abs(repro - inputs.maps).max()
            ),
        }
        print(
            f"{name}: offline default-map reproduction max |diff| "
            f"{meta[name]['offline_reproduction_of_stored_default_maps_max_abs_diff']:.3g}"
        )
    maps[ROW_REF] = a0_inputs.maps
    meta[ROW_REF] = {
        "run_id": A0_RUN_ID,
        "attempt": A0_ATTEMPT,
        "map_path": "stored default maps (mean, upstream 5x5 sigma-4 blur); reference only",
    }

    result: dict = {
        "rows": meta,
        "n_images": len(a0_inputs.image_ids),
        "n_defective": int((a0_inputs.labels == 1).sum()),
        "region_counts": {
            "grid_regions": len(regions),
            "by_type": {t: sum(r.region_type == t for r in regions) for t in ks.REGION_TYPES},
            "by_size": {k: sum(f"size:{r.size_bin}" == k for r in regions) for k in SIZE_KEYS},
            "by_width": {
                b: sum(ks.width_bucket(r.width) == b for r in regions) for b in ks.WIDTH_BUCKETS
            },
        },
        "confidence_level": CONFIDENCE_LEVEL,
        "points": {},
        "per_class": {},
        "vs_A0": {},
    }
    if result["n_defective"] != N_DEFECTIVE_EXPECTED:
        raise AssertionError("defective count")
    for name, m in maps.items():
        point = evaluate_maps(m, a0_inputs, config, regions, patch_size)
        result["points"][name] = point
        thr = point["pixel"]["0.05"]["threshold"]
        result["per_class"][name] = per_class(m, a0_inputs, config, regions, thr)
        print(f"{name}: AU-PRO@0.05 {point['aupro_005']:.4f}")

    arms = [a for a in maps if a not in (ROW_A0, ROW_REF)]
    keys = present_keys(regions, len(a0_inputs.image_ids))
    result["recall_ci_groups"] = keys
    verdicts = {}
    for name in [] if getattr(args, "skip_ci", False) else [*arms, ROW_REF]:
        entry = compare_to_a0(
            maps[name], maps[ROW_A0], a0_inputs, config, regions, keys, args.workers
        )
        if name == ROW_REF:
            entry.pop("selection")
        else:
            verdicts[name] = entry["selection"]
        result["vs_A0"][name] = entry
        print(f"{name} vs A0 done ({time.time() - t0:.0f} s)")
    kept = choose_arm(verdicts)
    result["selection"] = {
        "verdicts": verdicts,
        "kept_arm": kept,
        "rule": "k2b.md section 4, applied verbatim",
    }
    if sum(v["evidence_of_improvement"] for v in verdicts.values()) > 1:
        result["selection"]["note"] = "two arms pass: A1 - A2 CI and cost tie-break needed"
    result["seconds"] = time.time() - t0
    return result, maps


# ------------------------------------------------------------------------------------------------
# outputs: CSV, MLflow, panels
# ------------------------------------------------------------------------------------------------


def csv_rows(result: dict) -> list[dict]:
    """One row per (row, scope, metric, aggregation): the numbers README and the model card cite."""
    rows = []

    def add(row, scope, metric, agg, est, lo=None, hi=None, n=None, d=None):
        rows.append(
            {
                "row": row,
                "scope": scope,
                "metric": metric,
                "aggregation": agg,
                "estimate": est,
                "ci_lower": lo,
                "ci_upper": hi,
                "n_detected": d,
                "n_regions": n,
            }
        )

    for name, entry in result["vs_A0"].items():
        for c in entry["coprimary"]:
            for who, key in ((name, "a"), (f"{name} - A0", "diff")):
                ci = c[key]
                add(
                    who,
                    "pooled",
                    c["metric"],
                    c["aggregation"] or "pixel",
                    ci["estimate"],
                    ci["lower"],
                    ci["upper"],
                )
        for who, key in ((name, "a"), (f"{name} - A0", "diff")):
            ci = entry["p_ap"][key]
            add(who, "pooled", "P-AP", "pixel", ci["estimate"], ci["lower"], ci["upper"])
        for t, rec in entry["recall"].items():
            for k, pair in rec.items():
                for who, key in ((name, "a"), (f"{name} - A0", "diff")):
                    ci = pair[key]
                    add(
                        who,
                        "pooled",
                        f"recall[{k}]@pixelFPR{t}",
                        "pixel",
                        ci["estimate"],
                        ci["lower"],
                        ci["upper"],
                    )
    first = next(iter(result["vs_A0"].values()))
    for c in first["coprimary"]:
        ci = c["b"]
        add(
            ROW_A0,
            "pooled",
            c["metric"],
            c["aggregation"] or "pixel",
            ci["estimate"],
            ci["lower"],
            ci["upper"],
        )
    ci = first["p_ap"]["b"]
    add(ROW_A0, "pooled", "P-AP", "pixel", ci["estimate"], ci["lower"], ci["upper"])
    for t, rec in first["recall"].items():
        for k, pair in rec.items():
            ci = pair["b"]
            add(
                ROW_A0,
                "pooled",
                f"recall[{k}]@pixelFPR{t}",
                "pixel",
                ci["estimate"],
                ci["lower"],
                ci["upper"],
            )
    for name, point in result["points"].items():
        for t, px in point["pixel"].items():
            for k, (det, tot) in px["groups"].items():
                add(name, "pooled", f"count[{k}]@pixelFPR{t}", "pixel", det / tot, n=tot, d=det)
    for name, classes in result["per_class"].items():
        for cls, row in classes.items():
            add(name, cls, "AU-PRO@0.05", "pixel", row["aupro_005"])
            add(name, cls, "AU-PRO@0.30", "pixel", row["aupro_030"])
            for agg, im in row["image"].items():
                add(name, cls, "I-AUROC", agg, im["i_auroc"])
                add(name, cls, "FNR@FPR0.05", agg, im["fnr"])
            det, tot = row["recall_all_at_pooled_pixel_fpr_0.05"]
            add(name, cls, "count[all]@pixelFPR0.05", "pixel", det / tot, n=tot, d=det)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def log_mlflow(result: dict, config, args) -> list[str]:
    """One ``metrics`` run per (row, aggregation), tagged experiment k2b, arm, backbone."""
    from project1.ops.git import git_state
    from project1.ops.tracking import track_run
    from project1.pipeline.score_cell import REPO_ROOT

    commit, dirty = git_state(REPO_ROOT)
    logged = []
    for name, meta in result["rows"].items():
        if name == ROW_REF:
            continue
        entry = result["vs_A0"][name] if name != ROW_A0 else next(iter(result["vs_A0"].values()))
        side = "a" if name != ROW_A0 else "b"
        resolution = int(meta["resolution"])
        for agg in config.aggregations:
            with track_run(
                tracking_path=args.mlflow,
                run_id=meta["run_id"],
                run_kind="metrics",
                config=config,
                split_path=args.split,
                seed=int(meta["training_seed"]),
                resolution=resolution,
                submodule_commit=meta["submodule_commit"],
                git_commit=commit,
                git_dirty=dirty,
                aggregation=agg,
                extra_params={
                    "k2b_phase": "C",
                    "k2b_map_path": meta["map_path"],
                    "k2b_inference_attempt": meta["attempt"],
                },
                extra_tags={"experiment": "k2b", "arm": name, "backbone": BACKBONE},
                allow_kaizen_resolution=resolution not in config.resolutions,
            ) as run:
                for c in entry["coprimary"]:
                    if c["aggregation"] not in (None, agg):
                        continue
                    ci = c[side]
                    run.log_metric(
                        c["metric"], ci["estimate"], lower=ci["lower"], upper=ci["upper"]
                    )
                ci = entry["p_ap"][side]
                run.log_metric("P-AP", ci["estimate"], lower=ci["lower"], upper=ci["upper"])
            logged.append(run.mlflow_run_id)
    return logged


def _native_rgb(sample) -> np.ndarray:
    from PIL import Image

    with Image.open(sample.path) as im:
        return np.asarray(im.convert("RGB"))


def panels(result: dict, maps: dict, a0_inputs_ids, labels, classes, args, best: str) -> list:
    """Input | GT outline | A0 S1 | best-arm S1 (one fixed colour scale per row type)."""
    from PIL import Image, ImageDraw

    from project1.analysis.defect_geometry import dev_region_table

    rows = dev_region_table(args.data, args.split)
    scratches = sorted(
        (r for r in rows if ks.native_type(r) == ks.TYPE_SCRATCH), key=lambda r: -r["elongation"]
    )[:6]
    discs = sorted((r for r in rows if ks.native_type(r) == ks.TYPE_DISC), key=lambda r: r["id"])
    # three stamped discs from three different images, spread over the sorted list [A]
    picked, seen = [], set()
    for r in discs[:: max(1, len(discs) // 6)]:
        if r["id"] not in seen:
            picked.append(r)
            seen.add(r["id"])
        if len(picked) == 3:
            break
    samples = {s.id: s for s in _split_samples(args.data, load_split(args.split), "dev")}
    pos = {i: k for k, i in enumerate(a0_inputs_ids)}
    scales = {k: tuple(float(v) for v in np.percentile(maps[k], [1, 99.9])) for k in (ROW_A0, best)}
    out_dir = args.panel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    good = labels == 0
    info = []

    def native_map(name, k, native):
        w = ks.bilinear_matrix(256, native, False)
        return w @ maps[name][k].astype(np.float64) @ w.T

    for kind, chosen in (("scratch", scratches), ("disc", picked)):
        for n, r in enumerate(chosen, 1):
            s = samples[r["id"]]
            rgb = _native_rgb(s)
            native = rgb.shape[0]
            lab, _ = label_regions(read_mask(s.mask_path))
            region = lab == r["region"] + 1
            ys, xs = np.nonzero(region)
            side = max(160, int(1.6 * max(np.ptp(ys), np.ptp(xs))))
            y0 = int(np.clip(int(ys.mean()) - side // 2, 0, native - side))
            x0 = int(np.clip(int(xs.mean()) - side // 2, 0, native - side))
            crop = (slice(y0, y0 + side), slice(x0, x0 + side))
            reg = region[crop]
            edge = reg & ~(
                np.roll(reg, 1, 0) & np.roll(reg, -1, 0) & np.roll(reg, 1, 1) & np.roll(reg, -1, 1)
            )
            tiles = [rgb[crop].copy()]
            gt = rgb[crop].copy()
            gt[edge] = (0, 255, 0)
            tiles.append(gt)
            k = pos[r["id"]]
            peaks = {}
            for name in (ROW_A0, best):
                big = native_map(name, k, native)
                t = colorize(big[crop], *scales[name])
                t[edge] = (0, 255, 0)
                tiles.append(t)
                peak = float(big[region].max())
                peaks[name] = {
                    "peak": peak,
                    "percentile_in_good_grid_maps": float((maps[name][good] < peak).mean()),
                    "above_pooled_pixel_threshold_0.05": peak
                    >= result["points"][name]["pixel"]["0.05"]["threshold"],
                }
            tiles = [
                np.asarray(Image.fromarray(t).resize((256, 256), Image.Resampling.NEAREST))
                for t in tiles
            ]
            strip = Image.fromarray(np.concatenate(tiles, axis=1))
            canvas = Image.new("RGB", (strip.width, strip.height + 18), (255, 255, 255))
            canvas.paste(strip, (0, 18))
            ImageDraw.Draw(canvas).text(
                (4, 3),
                f"{kind} #{n} {r['id'].split('/')[-1]} reg {r['region']} elong "
                f"{r['elongation']:.1f} w {r['width']:.1f}px | input | GT | A0 S1 | {best} S1",
                fill=(0, 0, 0),
            )
            path = out_dir / f"{kind}_{n}.png"
            canvas.save(path)
            info.append(
                {
                    "panel": str(path),
                    "kind": kind,
                    "id": r["id"],
                    "region": r["region"],
                    "elongation": r["elongation"],
                    "width": r["width"],
                    "peaks": peaks,
                }
            )
    # one false alarm per class: the good dev image with the highest best-arm max score
    for cls in sorted(set(classes.tolist())):
        idx = list(np.flatnonzero((classes == cls) & good))
        k = max(idx, key=lambda i: float(maps[best][i].max()))
        image_id = a0_inputs_ids[k]
        rgb = _native_rgb(samples[image_id])
        native = rgb.shape[0]
        tiles = []
        hot = np.unravel_index(int(np.argmax(maps[best][k])), maps[best][k].shape)
        for name in (ROW_A0, best):
            t = colorize(native_map(name, k, native), *scales[name])
            tiles.append(np.asarray(Image.fromarray(t).resize((384, 384))))
        im = np.asarray(Image.fromarray(rgb).resize((384, 384)))
        canvas_arr = np.concatenate([im, *tiles], axis=1)
        canvas = Image.new("RGB", (canvas_arr.shape[1], 402), (255, 255, 255))
        canvas.paste(Image.fromarray(canvas_arr), (0, 18))
        d = ImageDraw.Draw(canvas)
        cy, cx = int(hot[0] * 384 / 256) + 18, int(hot[1] * 384 / 256)
        for off in (0, 384, 768):
            d.ellipse((off + cx - 14, cy - 14, off + cx + 14, cy + 14), outline=(0, 255, 255))
        d.text(
            (4, 3),
            f"false alarm {cls} {image_id.split('/')[-1]} | input | A0 S1 | {best} S1 "
            f"(cyan: {best} hottest pixel)",
            fill=(0, 0, 0),
        )
        path = out_dir / f"false_alarm_{cls}.png"
        canvas.save(path)
        info.append(
            {
                "panel": str(path),
                "kind": "false alarm",
                "class": cls,
                "id": image_id,
                "max_score": {n: float(maps[n][k].max()) for n in (ROW_A0, best)},
                "hottest_grid_pixel": [int(hot[0]), int(hot[1])],
            }
        )
    info.append({"colour_scales_1st_99.9th_pct_grid_maps": scales})
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", type=parse_arm, action="append", default=[])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--panels", action="store_true")
    ap.add_argument("--mlflow", type=Path, default=None, help="local store, e.g. mlruns/runs")
    ap.add_argument("--panel-dir", type=Path, default=Path("demo_out/k2b_phase_c"))
    ap.add_argument("--config", type=Path, default=Path("configs/round0.yaml"))
    ap.add_argument("--split", type=Path, default=Path("split.json"))
    ap.add_argument("--data", type=Path, default=Path("HSS-IAD"))
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--csv", type=Path, default=OUT_CSV)
    args = ap.parse_args(argv)
    result, maps = run(args)
    config = load_config(args.config)
    write_csv(args.csv, csv_rows(result))
    if args.mlflow is not None:
        result["mlflow_runs"] = log_mlflow(result, config, args)
    if args.panels:
        arms = [a for a in maps if a not in (ROW_A0, ROW_REF)]
        best = result["selection"]["kept_arm"] or max(
            arms, key=lambda a: result["points"][a]["aupro_005"]
        )
        from project1.pipeline import score_cell as sc

        a0 = sc.load_inputs(
            A0_RUN_ID,
            A0_ATTEMPT,
            config.aggregations,
            config=config,
            split_path=args.split,
            data_root=args.data,
            runs_root=args.runs_root,
        )
        result["panels"] = panels(
            result, maps, list(a0.image_ids), a0.labels, a0.classes, args, best
        )
        result["panel_arm"] = best
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {args.csv} ({result['seconds']:.0f} s)")


if __name__ == "__main__":
    main()


__all__ = ["_ci", "choose_arm", "selection_verdict"]
