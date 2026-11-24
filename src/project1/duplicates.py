"""Exact and near-duplicate detection for HSS-IAD Casting_class1..3 (task #6).

CPU only. Writes ``near_duplicate_groups.json`` (relative image ids only, consumed by the split
step #8), ``report.md`` and a few pair montages.

Run (from the repo root, with the dataset in ``HSS-IAD/``)::

    uv run python -m project1.duplicates --data HSS-IAD --out reports/duplicates

Method (options considered; ``report.md`` holds the computed evidence):

* **Exact**: sha256 of the file bytes (``hashlib``).
* **Perceptual hashes** (``imagehash``: pHash and dHash, 8x8 and 16x16): computed for every image
  and for every simulated copy. Whether an option is "used" is decided by explicit rules on the
  measured numbers (``hash_verdicts``), never asserted in prose.
* **Near (decision rule)**: thumbnail distance. Each image is converted to 8-bit grayscale
  (``convert("L")``), reduced to ``thumb`` x ``thumb`` with the Pillow BOX filter; the distance of
  two images is the mean absolute difference of the two thumbnails in gray levels (0..255).
  Two images are near duplicates when distance <= ``near_threshold`` (inclusive).
* **Groups**: connected components (single linkage) of the graph "distance <= threshold" over all
  images of all three classes. A group is ``exact`` if all members have the same sha256, else
  ``near``. Images in no group are not listed.
* **Calibration**: every ``cal_every``-th image (sorted by id) is copied with each modification in
  ``Params.mods``; original-vs-copy distances (thumbnail and hashes) are measured with the same
  functions and printed in the report.

Every constant lives in ``Params`` / ``DEFAULT_PARAMS`` and is printed in the report's
"Parameters" section. Every number and verdict sentence of the report is computed from ``res``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CLASSES = ("class1", "class2", "class3")
SPLITS = (("train", "train/good"), ("test_good", "test/good"), ("test_defective", "test/defective"))
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
FORMAT_VERSION = 1
HASH_FUNCS = {"phash": imagehash.phash, "dhash": imagehash.dhash}


@dataclass(frozen=True)
class Mod:
    """A simulated modification of an image (calibration).

    ``kind``: ``jpeg`` (value = quality), ``noise`` (value = sigma, gray levels), ``shift``
    (value = pixels, horizontal, edge-replicated), ``brightness`` (value = gray levels added).
    ``is_copy``: whether the modification stands for "the same capture re-saved/re-sent", i.e. a
    copy a duplicate detector SHOULD catch. Larger shifts and brightness changes are treated as
    different captures of the same part (design decision [A]).
    """

    key: str
    label: str
    kind: str
    value: float
    is_copy: bool


@dataclass(frozen=True)
class Params:
    thumb: int = 32  # thumbnail side in pixels
    near_threshold: float = 1.0  # gray levels, inclusive
    cal_every: int = 25  # calibration sample: every k-th image by sorted id
    cal_offset: int = 0  # ... starting at this index
    cal_seed: int = 20260101  # seeds the noise RNG; per (sample, modification) stream
    mods: tuple[Mod, ...] = (
        Mod("jpeg75", "JPEG re-encode q=75", "jpeg", 75, True),
        Mod("jpeg50", "JPEG re-encode q=50", "jpeg", 50, True),
        Mod("noise3", "additive Gaussian noise sigma=3", "noise", 3, True),
        Mod("shift2", "shift 2 px", "shift", 2, True),
        Mod("shift8", "shift 8 px", "shift", 8, False),
        Mod("bright3", "brightness +3", "brightness", 3, False),
    )
    # (function, hash_size) pairs, all from the imagehash library.
    hash_options: tuple[tuple[str, int], ...] = (
        ("phash", 8),
        ("phash", 16),
        ("dhash", 8),
        ("dhash", 16),
    )
    # A hash option is "not discriminative" if more than this % of images share their hash with a
    # non-identical (different sha256) image: such an option cannot tell a copy from an ordinary
    # neighbour. [A] 1% keeps the false-match share small next to the few duplicates expected.
    collision_limit_pct: float = 1.0
    # A method is "not robust" if fewer than this % of simulated copies (is_copy mods, pooled)
    # are still matched (hash within the Hamming budget / thumbnail within the threshold). [A]
    copy_recall_min_pct: float = 90.0
    # "Small Hamming distance" = at most this fraction of the hash bits (floored). [A]
    hamming_small_frac: float = 0.05
    hist_edges: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, float("inf"))
    nn_percentiles: tuple[float, ...] = (0, 1, 5, 50)
    montage_pairs: int = 3  # pairs saved below and above the threshold


DEFAULT_PARAMS = Params()


def opt_name(opt: tuple[str, int]) -> str:
    return f"{opt[0]}{opt[1]}x{opt[1]}"


def small_bits(opt: tuple[str, int], params: Params) -> int:
    return int(params.hamming_small_frac * opt[1] * opt[1])


def thumbnail(gray: Image.Image, size: int) -> np.ndarray:
    """``size`` x ``size`` BOX-filtered 8-bit grayscale thumbnail (flattened uint8)."""
    return np.asarray(gray.resize((size, size), Image.Resampling.BOX), dtype=np.uint8).ravel()


def image_hashes(gray: Image.Image, params: Params) -> dict:
    return {opt_name(o): HASH_FUNCS[o[0]](gray, hash_size=o[1]) for o in params.hash_options}


def scan(data: Path, params: Params = DEFAULT_PARAMS) -> tuple[list[dict], list[dict]]:
    """Read every image once. Returns (records sorted by id, unreadable files)."""
    recs, bad = [], []
    for c in CLASSES:
        root = data / f"Casting_{c}"
        for split, sub in SPLITS:
            folder = root / sub
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() not in IMG_EXTS:
                    continue
                rid = p.relative_to(data).as_posix()
                try:
                    sha = hashlib.sha256(p.read_bytes()).hexdigest()
                    with Image.open(p) as im:
                        g = im.convert("L")
                        thumb = thumbnail(g, params.thumb)
                        hashes = image_hashes(g, params)
                except Exception as e:  # list it, do not skip silently
                    bad.append({"id": rid, "error": type(e).__name__})
                    continue
                recs.append(
                    {
                        "id": rid,
                        "class": c,
                        "split": split,
                        "sha256": sha,
                        "hashes": hashes,
                        "thumb": thumb,
                    }
                )
    recs.sort(key=lambda r: r["id"])
    return recs, bad


def distance_matrix(recs: list[dict]) -> np.ndarray:
    """Pairwise mean absolute thumbnail difference (gray levels); diagonal = +inf."""
    t = np.stack([r["thumb"] for r in recs]).astype(np.float64)
    n = len(recs)
    d = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        d[i] = np.abs(t - t[i]).mean(axis=1)
    np.fill_diagonal(d, np.inf)
    return d


def build_groups(recs: list[dict], dist: np.ndarray, threshold: float) -> list[dict]:
    """Connected components of ``dist <= threshold``; singletons are dropped."""
    n = len(recs)
    ii, jj = np.where(np.triu(dist <= threshold, k=1))
    adj = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n))
    k, labels = connected_components(adj, directed=False)
    members: dict[int, list[int]] = defaultdict(list)
    for idx, lab in enumerate(labels):
        members[int(lab)].append(idx)
    groups = []
    for idxs in members.values():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda i: recs[i]["id"])
        same = len({recs[i]["sha256"] for i in idxs}) == 1
        groups.append(
            {
                "type": "exact" if same else "near",
                "members": [
                    {"id": recs[i]["id"], "class": recs[i]["class"], "split": recs[i]["split"]}
                    for i in idxs
                ],
            }
        )
    groups.sort(key=lambda g: g["members"][0]["id"])
    for n_, g in enumerate(groups, 1):
        g["group_id"] = f"g{n_:03d}"
    return [{"group_id": g["group_id"], "type": g["type"], "members": g["members"]} for g in groups]


def exact_groups(recs: list[dict]) -> list[list[str]]:
    by: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        by[r["sha256"]].append(r["id"])
    return sorted(sorted(v) for v in by.values() if len(v) > 1)


def pair_counts(recs: list[dict], dist: np.ndarray, threshold: float) -> dict:
    """Count image pairs with dist <= threshold by (kind, class scope).

    kind: train-test (train vs test_good/test_defective), test-test, train-train.
    scope: a class name when both images are in it, else ``cross``.
    """
    out: dict[str, Counter] = {
        "train-test": Counter(),
        "test-test": Counter(),
        "train-train": Counter(),
    }
    for i, j in zip(*np.where(np.triu(dist <= threshold, k=1)), strict=True):
        a, b = recs[i], recs[j]
        tr = [a["split"] == "train", b["split"] == "train"]
        kind = "train-train" if all(tr) else "train-test" if any(tr) else "test-test"
        scope = a["class"] if a["class"] == b["class"] else "cross"
        out[kind][scope] += 1
    return {k: dict(v) for k, v in out.items()}


def leakage(recs: list[dict], groups: list[dict]) -> dict:
    """Per class x test label: test images with a train member / with another test member."""
    split_of = {r["id"]: r for r in recs}
    n_total = Counter((r["class"], r["split"]) for r in recs if r["split"] != "train")
    with_train: Counter = Counter()
    with_test: Counter = Counter()
    for g in groups:
        for m in g["members"]:
            if m["split"] == "train":
                continue
            others = [o for o in g["members"] if o["id"] != m["id"]]
            if any(o["split"] == "train" for o in others):
                with_train[(m["class"], m["split"])] += 1
            if any(o["split"] != "train" for o in others):
                with_test[(m["class"], m["split"])] += 1
    assert all(m["id"] in split_of for g in groups for m in g["members"])
    return {
        f"{c}/{s}": {
            "n": n_total[(c, s)],
            "with_train_dup": with_train[(c, s)],
            "with_test_dup": with_test[(c, s)],
        }
        for c in CLASSES
        for s in ("test_good", "test_defective")
    }


def nn_histogram(values: np.ndarray, edges: tuple[float, ...]) -> list[int]:
    return [
        int(((values >= lo) & (values < hi)).sum())
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]


def hash_collisions(recs: list[dict], params: Params) -> dict[str, int]:
    """Per hash option: images that share their hash with an image of a different sha256."""
    out = {}
    for o in params.hash_options:
        name = opt_name(o)
        by: dict[str, list[str]] = defaultdict(list)
        for r in recs:
            by[str(r["hashes"][name])].append(r["sha256"])
        out[name] = sum(len(v) for v in by.values() if len(set(v)) > 1)
    return out


# --------------------------------------------------------------------------- calibration


def apply_mod(mod: Mod, arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a modified copy of the 2-D uint8 array ``arr``."""
    if mod.kind == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(arr, "L").save(buf, format="JPEG", quality=int(mod.value))
        buf.seek(0)
        with Image.open(buf) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8).copy()
    if mod.kind == "noise":
        noisy = arr.astype(np.float64) + rng.normal(0.0, mod.value, arr.shape)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    if mod.kind == "shift":
        s = int(mod.value)
        return np.pad(arr, ((0, 0), (s, 0)), mode="edge")[:, : arr.shape[1]].copy()
    if mod.kind == "brightness":
        return np.clip(arr.astype(np.int64) + int(mod.value), 0, 255).astype(np.uint8)
    raise ValueError(f"unknown modification kind {mod.kind!r}")


def calibrate(recs: list[dict], data: Path, params: Params = DEFAULT_PARAMS) -> dict:
    """Original-vs-copy distances for a deterministic sample of ``recs``.

    Sample rule: ``recs[cal_offset::cal_every]`` (recs sorted by id). Noise uses
    ``default_rng([cal_seed, sample_index, mod_index])``. Distances use the same ``thumbnail``
    function as the real scan; hashes the same ``image_hashes`` options. Percentiles use numpy's
    default (linear interpolation).
    """
    sample = recs[params.cal_offset :: params.cal_every]
    dists: list[list[float]] = [[] for _ in params.mods]
    same = [Counter() for _ in params.mods]
    small = [Counter() for _ in params.mods]
    for si, r in enumerate(sample):
        with Image.open(data / r["id"]) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8).copy()
        for mi, mod in enumerate(params.mods):
            rng = np.random.default_rng([params.cal_seed, si, mi])
            cim = Image.fromarray(apply_mod(mod, arr, rng), "L")
            d = np.abs(thumbnail(cim, params.thumb).astype(np.float64) - r["thumb"]).mean()
            dists[mi].append(float(d))
            for o, h in image_hashes(cim, params).items():
                ham = int(h - r["hashes"][o])
                same[mi][o] += ham == 0
                small[mi][o] += ham <= small_bits(_opt_by_name(params, o), params)
    rows = []
    for mi, mod in enumerate(params.mods):
        v = np.array(dists[mi])
        rows.append(
            {
                "key": mod.key,
                "label": mod.label,
                "is_copy": mod.is_copy,
                "n": len(v),
                "median": float(np.median(v)) if len(v) else float("nan"),
                "p95": float(np.percentile(v, 95)) if len(v) else float("nan"),
                "max": float(v.max()) if len(v) else float("nan"),
                "caught": int((v <= params.near_threshold).sum()),
                "hash_same": {o: same[mi][o] for o in map(opt_name, params.hash_options)},
                "hash_small": {o: small[mi][o] for o in map(opt_name, params.hash_options)},
            }
        )
    return {"n_sampled": len(sample), "rows": rows}


def _opt_by_name(params: Params, name: str) -> tuple[str, int]:
    return next(o for o in params.hash_options if opt_name(o) == name)


def _pct(num: int, den: int) -> float:
    return 100.0 * num / den if den else float("nan")


def pooled_copy_recall(cal: dict, params: Params) -> dict:
    """Pooled over ``is_copy`` modifications: % of copies matched, per method."""
    rows = [r for r in cal["rows"] if r["is_copy"]]
    n = sum(r["n"] for r in rows)
    out = {
        "n": n,
        "thumb": _pct(sum(r["caught"] for r in rows), n),
        "hash_small": {},
        "hash_same": {},
    }
    for o in map(opt_name, params.hash_options):
        out["hash_small"][o] = _pct(sum(r["hash_small"][o] for r in rows), n)
        out["hash_same"][o] = _pct(sum(r["hash_same"][o] for r in rows), n)
    return out


def hash_verdicts(res: dict) -> dict[str, dict]:
    """Rule-based verdict per hash option, from computed numbers only.

    Rules (constants in ``Params``): ``not discriminative`` if collisions among non-identical
    images exceed ``collision_limit_pct`` % of images; ``not robust`` if the pooled share of
    simulated copies within the Hamming budget is below ``copy_recall_min_pct`` %. An option that
    fails neither rule is "usable"; it is still not part of the decision rule (the thumbnail
    distance is), and the verdict text says so.
    """
    p: Params = res["params"]
    n = len(res["recs"])
    rec = res["copy_recall"]
    out = {}
    for o in p.hash_options:
        name = opt_name(o)
        coll = res["hash_collisions"][name]
        coll_pct = _pct(coll, n)
        rob = rec["hash_small"][name]
        bits = small_bits(o, p)
        reasons = []
        if not coll_pct <= p.collision_limit_pct:
            reasons.append("not discriminative")
        if not rob >= p.copy_recall_min_pct:
            reasons.append("not robust to copies")
        why = (
            f"{coll} of {n} images ({coll_pct:.1f}%) share their hash with a different image "
            f"(limit {p.collision_limit_pct:g}%); {rob:.1f}% of simulated copies stay within "
            f"{bits} bits (minimum {p.copy_recall_min_pct:g}%)"
        )
        if reasons:
            out[name] = {"used": "diagnostic only", "why": f"{' and '.join(reasons)}: {why}"}
        else:
            out[name] = {
                "used": "no (usable, but the decision rule is the thumbnail distance)",
                "why": f"passes both rules: {why}",
            }
    return out


def analyze(data: Path, threshold: float | None = None, params: Params = DEFAULT_PARAMS) -> dict:
    if threshold is not None:
        params = replace(params, near_threshold=threshold)
    threshold = params.near_threshold
    recs, bad = scan(data, params)
    dist = distance_matrix(recs)
    groups = build_groups(recs, dist, threshold)
    is_train = np.array([r["split"] == "train" for r in recs])
    is_test = ~is_train
    nn_all = dist.min(axis=1) if len(recs) > 1 else np.array([])
    nn_test_train = (
        dist[np.ix_(is_test, is_train)].min(axis=1)
        if is_test.any() and is_train.any()
        else np.array([])
    )
    nn_test_test = dist[np.ix_(is_test, is_test)].min(axis=1) if is_test.sum() > 1 else np.array([])
    cal = calibrate(recs, data, params)
    res = {
        "params": params,
        "recs": recs,
        "dist": dist,
        "unreadable": bad,
        "groups": groups,
        "exact": exact_groups(recs),
        "pairs": pair_counts(recs, dist, threshold),
        "leakage": leakage(recs, groups),
        "nn_hist_all": nn_histogram(nn_all, params.hist_edges),
        "nn_hist_test_train": nn_histogram(nn_test_train, params.hist_edges),
        "nn_test_train_min": float(nn_test_train.min()) if len(nn_test_train) else float("nan"),
        "nn_test_test_min": float(nn_test_test.min()) if len(nn_test_test) else float("nan"),
        "nn_pctiles": [float(v) for v in np.percentile(nn_all, params.nn_percentiles)]
        if len(nn_all)
        else [],
        "hash_collisions": hash_collisions(recs, params),
        "calibration": cal,
        "copy_recall": pooled_copy_recall(cal, params),
        "threshold": threshold,
    }
    return res


def groups_payload(res: dict) -> dict:
    """Content of ``near_duplicate_groups.json`` (deterministic: no times, no absolute paths)."""
    return {
        "format_version": FORMAT_VERSION,
        "id_root": "relative to the dataset root (e.g. Casting_class1/train/good/x.jpg)",
        "distance": f"mean abs diff of {res['params'].thumb}x{res['params'].thumb} BOX grayscale "
        "thumbnails (gray levels)",
        "near_threshold": res["threshold"],
        "n_images": len(res["recs"]),
        "n_unreadable": len(res["unreadable"]),
        "groups": res["groups"],
    }


def _pairs_near(res: dict, below: bool) -> list[tuple[int, int, float]]:
    d, t = res["dist"], res["threshold"]
    ii, jj = np.where(np.triu(np.isfinite(d), k=1))
    vals = d[ii, jj]
    if below:
        mask = vals <= t
        order = np.argsort(-vals[mask], kind="stable")  # closest to threshold first
    else:
        mask = vals > t
        order = np.argsort(vals[mask], kind="stable")
    sel = list(zip(ii[mask][order], jj[mask][order], vals[mask][order], strict=True))
    return [(int(i), int(j), float(v)) for i, j, v in sel[: res["params"].montage_pairs]]


def save_pair_montages(res: dict, data: Path, out: Path) -> list[dict]:
    """Save side-by-side montages of pairs just below / just above the threshold."""
    out.mkdir(parents=True, exist_ok=True)
    recs, saved = res["recs"], []
    for tag, below in (("below", True), ("above", False)):
        for n, (i, j, v) in enumerate(_pairs_near(res, below), 1):
            ims = []
            for r in (recs[i], recs[j]):
                with Image.open(data / r["id"]) as im:
                    ims.append(im.convert("L").resize((384, 384), Image.Resampling.BOX))
            canvas = Image.new("L", (384 * 2 + 8, 384), 255)
            canvas.paste(ims[0], (0, 0))
            canvas.paste(ims[1], (392, 0))
            name = f"{tag}_{n}.png"
            canvas.save(out / name, optimize=False)
            saved.append(
                {
                    "file": name,
                    "tag": tag,
                    "distance": round(v, 3),
                    "a": recs[i]["id"],
                    "b": recs[j]["id"],
                }
            )
    return saved


# --------------------------------------------------------------------------- report


def _mod_status(row: dict) -> str:
    if row["n"] == 0:
        return "n/a"
    if row["caught"] == row["n"]:
        return "caught"
    return "not caught" if row["caught"] == 0 else "partly caught"


def _fmt_list(items: list[str]) -> str:
    return ", ".join(items) if items else "none"


def render_parameters(res: dict) -> list[str]:
    p: Params = res["params"]
    L = [
        "| parameter | value |",
        "|---|---|",
        f"| thumbnail size | {p.thumb}x{p.thumb}, grayscale, Pillow BOX |",
        f"| near threshold (inclusive, gray levels) | {p.near_threshold:g} |",
        f"| calibration sample | every {p.cal_every}th image by sorted id, offset {p.cal_offset}, "
        f"all splits and classes |",
        f"| calibration noise seed | {p.cal_seed} |",
        f"| hash options (imagehash) | {', '.join(opt_name(o) for o in p.hash_options)} |",
        f"| collision limit (% of images) | {p.collision_limit_pct:g} |",
        f"| minimum copy recall (% of copies) | {p.copy_recall_min_pct:g} |",
        f"| small Hamming distance | at most {p.hamming_small_frac:g} of the hash bits (floored) |",
        f"| nearest-neighbour histogram edges | {list(p.hist_edges)} |",
        f"| nearest-neighbour percentiles | {list(p.nn_percentiles)} |",
        f"| montage pairs per side | {p.montage_pairs} |",
    ]
    for m in p.mods:
        L.append(
            f"| modification `{m.key}` | {m.label}; "
            f"{'counts as a copy' if m.is_copy else 'not a copy (different capture)'} |"
        )
    return L


def render_report(res: dict, montages: list[dict]) -> str:
    L: list[str] = []
    a = L.append
    p: Params = res["params"]
    t = res["threshold"]
    recs = res["recs"]
    cal = res["calibration"]
    rec = res["copy_recall"]
    verdicts = hash_verdicts(res)
    a("# Duplicate / near-duplicate check, Casting 1-3 (task #6)")
    a("")
    a("All numbers are [M], computed by `project1.duplicates` from the dataset. Aggregates and")
    a("relative image ids only.")
    a("")
    a("## How to reproduce")
    a("")
    a("```bash")
    a("uv run python -m project1.duplicates --data HSS-IAD --out reports/duplicates")
    a("```")
    a("")
    a("Rewrites this report and `near_duplicate_groups.json` (byte-identical across runs) and the")
    a("pair montages in `pairs/` (not committed: they contain dataset images).")
    a("")
    a("## Parameters")
    a("")
    L.extend(render_parameters(res))
    a("")
    a("## Method note (options considered)")
    a("")
    a("| option | used? | why |")
    a("|---|---|---|")
    a("| sha256 of file bytes (`hashlib`) | yes, exact matches | finds byte-identical files only |")
    for o in p.hash_options:
        v = verdicts[opt_name(o)]
        a(f"| {o[0]} {o[1]}x{o[1]} (`imagehash.{o[0]}`) | {v['used']} | {v['why']} |")
    thumb_ok = rec["thumb"] >= p.copy_recall_min_pct
    a(
        f"| thumbnail distance ({p.thumb}x{p.thumb} BOX grayscale, mean abs difference, gray "
        f"levels) | yes, near matches | decision rule by design; {rec['thumb']:.1f}% of simulated "
        f"copies are within {t:g} gray levels (minimum {p.copy_recall_min_pct:g}%"
        f"{'' if thumb_ok else ', NOT MET'}) |"
    )
    a("")
    a(
        f"**Near-duplicate rule:** distance <= **{t:g}** gray levels (inclusive). Groups are connected"
    )
    a("components over all images of all three classes (single linkage). Group type is `exact` if")
    a("all members have equal sha256, else `near`.")
    a("")
    a("### Hash options on the real images and on simulated copies")
    a("")
    a(f"Simulated copies: {rec['n']} (modifications marked as copies x {cal['n_sampled']} sampled")
    a("images, pooled). Matched = hash within the small-Hamming budget.")
    a("")
    a(
        "| option | images sharing a hash with a different image | % of images | copies with the same hash | copies within the Hamming budget |"
    )
    a("|---|---|---|---|---|")
    for o in p.hash_options:
        nm = opt_name(o)
        c = res["hash_collisions"][nm]
        a(
            f"| {nm} | {c} | {_pct(c, len(recs)):.1f} | {rec['hash_same'][nm]:.1f}% | "
            f"{rec['hash_small'][nm]:.1f}% (<= {small_bits(o, p)} bits) |"
        )
    a("")
    a("Per modification, % of copies with the same hash / within the Hamming budget, and the")
    a(f"thumbnail match (distance <= {t:g}):")
    a("")
    names = [opt_name(o) for o in p.hash_options]
    a("| modification | thumbnail | " + " | ".join(names) + " |")
    a("|---|---|" + "---|" * len(names))
    for r in cal["rows"]:
        cells = [
            f"{_pct(r['hash_same'][nm], r['n']):.0f}% / {_pct(r['hash_small'][nm], r['n']):.0f}%"
            for nm in names
        ]
        a(f"| {r['label']} | {_pct(r['caught'], r['n']):.0f}% | " + " | ".join(cells) + " |")
    a("")
    a("## Threshold justification")
    a("")
    a(
        f"Calibration on {cal['n_sampled']} sampled images (every {p.cal_every}th by sorted id), "
        "distance between the original and a modified copy (median / 95th percentile / max), "
        "measured with the same thumbnail function [M]:"
    )
    a("")
    a("| modification | counts as copy | median | p95 | max | copies <= threshold | status |")
    a("|---|---|---|---|---|---|---|")
    for r in cal["rows"]:
        a(
            f"| {r['label']} | {'yes' if r['is_copy'] else 'no'} | {r['median']:.3f} | "
            f"{r['p95']:.3f} | {r['max']:.3f} | {r['caught']}/{r['n']} | {_mod_status(r)} |"
        )
    a("")
    by_status: dict[str, list[str]] = defaultdict(list)
    for r in cal["rows"]:
        by_status[_mod_status(r)].append(r["label"])
    a(
        f"At threshold {t:g}: caught: {_fmt_list(by_status['caught'])}; partly caught: "
        f"{_fmt_list(by_status['partly caught'])}; not caught: {_fmt_list(by_status['not caught'])}."
    )
    missed = [r["label"] for r in cal["rows"] if r["is_copy"] and r["caught"] < r["n"]]
    wrongly = [r["label"] for r in cal["rows"] if not r["is_copy"] and r["caught"] > 0]
    a(
        f"Modifications marked as copies that are not fully caught: {_fmt_list(missed)}. "
        f"Modifications marked as different captures that are partly or fully caught: "
        f"{_fmt_list(wrongly)}."
    )
    a("")
    pct = res["nn_pctiles"]
    a("Nearest-neighbour distance (each image to its closest other image, any split/class):")
    a("")
    a(
        "- percentiles "
        + " / ".join(f"{q:g}" for q in p.nn_percentiles)
        + ": "
        + " / ".join(f"{v:.3f}" for v in pct)
    )
    a("")
    a("| distance bin | all images | test -> nearest train |")
    a("|---|---|---|")
    for k, (lo, hi) in enumerate(zip(p.hist_edges[:-1], p.hist_edges[1:], strict=True)):
        lab = f"[{lo:g}, {hi:g})" if np.isfinite(hi) else f">= {lo:g}"
        a(f"| {lab} | {res['nn_hist_all'][k]} | {res['nn_hist_test_train'][k]} |")
    a("")
    h = res["nn_hist_all"]
    nz = [k for k, v in enumerate(h) if v]
    gaps = (
        [
            f"[{p.hist_edges[k]:g}, {p.hist_edges[k + 1]:g})"
            for k in range(nz[0], nz[-1] + 1)
            if h[k] == 0
        ]
        if nz
        else []
    )
    if pct and 1 in p.nn_percentiles:
        p1 = pct[list(p.nn_percentiles).index(1)]
        rel = "below" if t < p1 else "at or above"
        a(
            f"The smallest nearest-neighbour distance is {pct[0]:.3f}. The threshold {t:g} is "
            f"{rel} the 1st percentile of nearest-neighbour distances ({p1:.3f})."
        )
    if nz:
        if gaps:
            a(f"Histogram bins empty between the first and last non-empty bin: {_fmt_list(gaps)}.")
        else:
            a(
                "No histogram bin is empty between the first and last non-empty bin: there is no "
                "gap in the distribution, so the threshold is a convention anchored on the "
                "calibration above, not a natural cut."
            )
    a("")
    a(
        "Pairs just below / above the threshold (montages in `pairs/`, left = first id, right = second id):"
    )
    a("")
    a("| file | side of threshold | distance | a | b |")
    a("|---|---|---|---|---|")
    for m in montages:
        a(f"| {m['file']} | {m['tag']} | {m['distance']} | {m['a']} | {m['b']} |")
    a("")
    a("## Files scanned")
    a("")
    cnt = Counter((r["class"], r["split"]) for r in recs)
    a("| class | train | test good | test defective |")
    a("|---|---|---|---|")
    for c in CLASSES:
        a(f"| {c} | {cnt[(c, 'train')]} | {cnt[(c, 'test_good')]} | {cnt[(c, 'test_defective')]} |")
    a("")
    a("## Exact duplicates (sha256)")
    a("")
    ex = res["exact"]
    if not ex:
        a(
            f"None: all {len(recs)} files have distinct sha256 (within and across splits and classes)."
        )
    else:
        for g in ex:
            a(f"- {', '.join(g)}")
    a("")
    a("## Near duplicates")
    a("")
    a(f"Threshold {t:g}. Image pairs with distance <= threshold, counted separately:")
    a("")
    a("| kind | class1 | class2 | class3 | cross-class |")
    a("|---|---|---|---|---|")
    for kind in ("train-test", "test-test", "train-train"):
        pc = res["pairs"][kind]
        a(f"| {kind} | " + " | ".join(str(pc.get(s, 0)) for s in (*CLASSES, "cross")) + " |")
    a("")
    a(
        f"Groups: **{len(res['groups'])}** ({sum(g['type'] == 'exact' for g in res['groups'])} exact)."
    )
    for g in res["groups"]:
        a(
            f"- {g['group_id']} ({g['type']}): "
            + ", ".join(f"{m['id']} [{m['split']}]" for m in g["members"])
        )
    a("")
    a("## Leakage summary")
    a("")
    a("| class / test label | test images | with train duplicate | with another test duplicate |")
    a("|---|---|---|---|")
    for k, v in res["leakage"].items():
        a(f"| {k} | {v['n']} | {v['with_train_dup']} | {v['with_test_dup']} |")
    a("")
    n_tt = sum(v["with_train_dup"] for v in res["leakage"].values())
    n_tst = sum(res["pairs"]["test-test"].values())
    if not res["groups"]:
        a(
            f"**No duplicates found** at threshold {t:g} (and none by sha256): the empty group list "
            "in `near_duplicate_groups.json` means checked and clean, not 'not run'."
        )
    else:
        a(
            f"**{n_tt}** test images have a train duplicate/near-duplicate; **{n_tst}** test-test "
            "pairs exist."
        )
    a("")
    a(
        f"Closest test -> train distance over all test images: **{res['nn_test_train_min']:.2f}** gray levels [M]."
    )
    a(
        f"Closest test -> other test distance over all test images: **{res['nn_test_test_min']:.2f}** gray levels [M]."
    )
    a("")
    a("What this means for dev/holdout validity: the split (#8) must keep every group on one side")
    a("(plan 7.2, O2); groups are exported for that. Any train-test duplicate would make test")
    a("scores optimistic; with the numbers above:")
    a("")
    closest = min(res["nn_test_train_min"], res["nn_test_test_min"])
    if n_tt == 0 and n_tst == 0:
        a(
            f"- No test image has a train or test duplicate at threshold {t:g}; the closest "
            f"test-train pair is {res['nn_test_train_min']:.2f} and the closest test-test pair "
            f"is {res['nn_test_test_min']:.2f} gray levels apart, so this conclusion holds for any "
            f"threshold below {closest:.2f}."
        )
        n_tr = len(res["groups"])
        a(
            f"- The {n_tr} group(s) are all train-train, so they cannot leak across dev/holdout; "
            "they matter only if #8 splits train data, and are exported anyway."
        )
    else:
        a("- Test images with a train duplicate make their scores optimistic; keep them in one")
        a("  group-side of the split and treat their results with that caveat.")
    a("- Nothing is removed here (out of scope; needs the owner and a plan 14 entry).")
    a("")
    a("## Output file format")
    a("")
    a("`near_duplicate_groups.json` (format_version 1). Only images in a group appear. Example:")
    a("")
    a("```json")
    a(
        json.dumps(
            {
                "format_version": FORMAT_VERSION,
                "near_threshold": t,
                "groups": [
                    {
                        "group_id": "g001",
                        "type": "near",
                        "members": [
                            {
                                "id": "Casting_class2/test/good/a.jpg",
                                "class": "class2",
                                "split": "test_good",
                            },
                            {
                                "id": "Casting_class2/train/good/b.jpg",
                                "class": "class2",
                                "split": "train",
                            },
                        ],
                    }
                ],
            },
            indent=2,
        )
    )
    a("```")
    a("")
    a(
        "`split` is one of `train`, `test_good`, `test_defective`. Ids are relative to the dataset root."
    )
    a("")
    a("## Unreadable images")
    a("")
    if res["unreadable"]:
        for b in res["unreadable"]:
            a(f"- {b['id']}: {b['error']}")
    else:
        a("None: every image decoded.")
    a("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("HSS-IAD"))
    ap.add_argument("--out", type=Path, default=Path("reports/duplicates"))
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args(argv)
    res = analyze(args.data, args.threshold)
    args.out.mkdir(parents=True, exist_ok=True)
    montages = save_pair_montages(res, args.data, args.out / "pairs")
    text = json.dumps(groups_payload(res), indent=2, sort_keys=True) + "\n"
    (args.out / "near_duplicate_groups.json").write_bytes(text.encode("utf-8"))
    (args.out / "report.md").write_bytes(render_report(res, montages).encode("utf-8"))
    print(f"{len(res['groups'])} groups; wrote {args.out}")


if __name__ == "__main__":
    main()
