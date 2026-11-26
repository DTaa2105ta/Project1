"""Dev/holdout split of the official test images of Casting_class1..3 (task #8).

CPU only. Works from **file names and labels only**: no image is opened, so the holdout is not
inspected. Writes ``split.json`` (committed) with its own sha256.

Run (from the repo root, with the dataset in ``HSS-IAD/``)::

    uv run python -m project1.split --data HSS-IAD --config configs/round0.yaml \\
        --groups reports/duplicates/near_duplicate_groups.json --out split.json

Image id (owned by this task, recorded by #48): the path relative to the dataset root with
forward slashes, e.g. ``Casting_class1/test/good/x.jpg``. Names: sets ``dev`` / ``holdout``,
classes ``Casting_class1``..``Casting_class3``, labels ``good`` / ``defective``.

Split rule
----------
* Ratio and seed come from the frozen config (``split.ratio``, ``split.seed``); nothing is
  hard-coded. The seed is used only here (numpy ``default_rng(seed)``, one stream, fixed order).
* Strata: class x label (6 strata). A stratum of ``n`` images gets
  ``n_dev = floor(n * ratio_dev + 0.5)`` dev images (round half up), the rest go to holdout.
* Near-duplicate groups (from #6): only members that are official test images matter (train
  members cannot leak across dev/holdout). A group with >= 2 test members is placed **wholly on
  one side**. Groups are handled first, in a seeded random order; each goes to the side where it
  causes the smaller total overshoot of the strata targets (ties: seeded coin). The remaining
  single images then fill each stratum up to its target, chosen by a seeded permutation. A
  group can therefore make a stratum deviate from its target; every deviation is written to
  ``strata`` (``target_dev`` vs ``dev``) and to ``deviations``.
* Without a group list the script fails unless ``--no-group-list`` is given; that fact is then
  recorded in ``group_list``.

sha256 convention
-----------------
``sha256`` is the hash of the canonical JSON of the document **without** its ``sha256`` key:
``json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)`` encoded as UTF-8.
It is stored in the ``sha256`` key of the same file. The file itself is written with
``indent=2``, sorted keys and LF line endings, so it is byte-identical on Windows and Linux.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from project1.core.config import config_hash, load_config

FORMAT_VERSION = 1
CLASSES = ("Casting_class1", "Casting_class2", "Casting_class3")
LABELS = ("good", "defective")
SETS = ("dev", "holdout")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
ID_ROOT = "relative to the dataset root, forward slashes (e.g. Casting_class1/test/good/x.jpg)"


def list_test_images(data: Path) -> dict[tuple[str, str], list[str]]:
    """Official test image ids per stratum ``(class, label)``, sorted. File names only."""
    strata: dict[tuple[str, str], list[str]] = {}
    for cls in CLASSES:
        for label in LABELS:
            folder = data / cls / "test" / label
            if not folder.is_dir():
                raise FileNotFoundError(f"missing test folder: {folder}")
            ids = sorted(
                p.relative_to(data).as_posix()
                for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            )
            strata[(cls, label)] = ids
    return strata


def load_groups(path: Path) -> tuple[list[list[str]], str]:
    """Read the #6 group file: (member-id lists, sha256 of its LF-normalized bytes)."""
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("format_version") != 1:
        raise ValueError(
            f"{path}: unsupported group file format_version {doc.get('format_version')!r}"
        )
    groups = [[m["id"] for m in g["members"]] for g in doc["groups"]]
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    return groups, digest


def n_dev_for(n: int, ratio_dev: float) -> int:
    """Dev count of a stratum with ``n`` images: ``floor(n * ratio_dev + 0.5)`` (round half up)."""
    return min(n, math.floor(n * ratio_dev + 0.5 + 1e-9))


def assign(
    strata: dict[tuple[str, str], list[str]],
    groups: list[list[str]],
    ratio_dev: float,
    seed: int,
) -> dict[str, str]:
    """Return ``{image id: 'dev' | 'holdout'}`` following the module's split rule."""
    rng = np.random.default_rng(seed)
    keys = sorted(strata)
    stratum_of = {i: k for k, ids in strata.items() for i in ids}
    target = {k: n_dev_for(len(strata[k]), ratio_dev) for k in keys}
    target_hold = {k: len(strata[k]) - target[k] for k in keys}

    # Units with >= 2 official test images (train members and unknown ids are ignored).
    units = sorted(
        sorted({i for i in g if i in stratum_of})
        for g in groups
        if sum(i in stratum_of for i in g) >= 2
    )
    side: dict[str, str] = {}
    got = {s: {k: 0 for k in keys} for s in SETS}
    for idx in rng.permutation(len(units)):
        members = units[int(idx)]
        count: dict[tuple[str, str], int] = {}
        for i in members:
            count[stratum_of[i]] = count.get(stratum_of[i], 0) + 1
        cost = {}
        for s, tgt in (("dev", target), ("holdout", target_hold)):
            cost[s] = sum(max(0, got[s][k] + n - tgt[k]) for k, n in count.items())
        if cost["dev"] != cost["holdout"]:
            chosen = min(SETS, key=lambda s: cost[s])
        else:
            chosen = SETS[int(rng.integers(2))]
        for k, n in count.items():
            got[chosen][k] += n
        for i in members:
            side[i] = chosen

    for k in keys:
        rest = [i for i in strata[k] if i not in side]
        order = rng.permutation(len(rest))
        n_dev_rest = min(len(rest), max(0, target[k] - got["dev"][k]))
        for pos, j in enumerate(order):
            side[rest[int(j)]] = "dev" if pos < n_dev_rest else "holdout"
    return side


def build_split(
    data: Path,
    config_path: Path,
    groups_path: Path | None,
    *,
    no_group_list: bool = False,
) -> dict:
    """Build the full ``split.json`` document (including its ``sha256``)."""
    if groups_path is None and not no_group_list:
        raise ValueError("no group list given: pass --groups FILE or, explicitly, --no-group-list")
    if groups_path is not None and not groups_path.is_file():
        raise FileNotFoundError(
            f"group list not found: {groups_path} (run project1.duplicates first, "
            "or pass --no-group-list to record that no group list was used)"
        )
    cfg = load_config(config_path)
    strata = list_test_images(data)
    if groups_path is not None:
        groups, groups_sha = load_groups(groups_path)
    else:
        groups, groups_sha = [], None
    side = assign(strata, groups, cfg.split.ratio.dev, cfg.split.seed)

    in_test = {i for ids in strata.values() for i in ids}
    n_group_units = sum(sum(i in in_test for i in g) >= 2 for g in groups)
    strata_rows, deviations, images = [], [], {c: [] for c in CLASSES}
    for (cls, label), ids in sorted(strata.items()):
        n_dev = sum(side[i] == "dev" for i in ids)
        tgt = n_dev_for(len(ids), cfg.split.ratio.dev)
        strata_rows.append(
            {
                "class": cls,
                "label": label,
                "n": len(ids),
                "target_dev": tgt,
                "dev": n_dev,
                "holdout": len(ids) - n_dev,
            }
        )
        if n_dev != tgt:
            deviations.append(f"{cls}/{label}: dev {n_dev} vs target {tgt} (near-duplicate group)")
        images[cls] += [{"id": i, "label": label, "set": side[i]} for i in ids]
    for cls in CLASSES:
        images[cls].sort(key=lambda r: r["id"])

    doc = {
        "format_version": FORMAT_VERSION,
        "id_root": ID_ROOT,
        "sets": list(SETS),
        "classes": list(CLASSES),
        "labels": list(LABELS),
        "seed": cfg.split.seed,
        "ratio": {"dev": cfg.split.ratio.dev, "holdout": cfg.split.ratio.holdout},
        "config_sha256": config_hash(cfg),
        "rounding": "n_dev = floor(n * ratio_dev + 0.5) per class x label stratum; rest holdout",
        "group_list": {
            "used": groups_path is not None,
            "sha256": groups_sha,
            "n_groups_with_2plus_test_images": n_group_units,
        },
        "strata": strata_rows,
        "deviations": deviations,
        "n_images": len(in_test),
        "images": images,
    }
    doc["sha256"] = document_hash(doc)
    return doc


def document_hash(doc: dict) -> str:
    """sha256 of the canonical JSON of ``doc`` without its ``sha256`` key (see module docstring)."""
    body = {k: v for k, v in doc.items() if k != "sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def render(doc: dict) -> str:
    """File content: indented, sorted keys, LF, trailing newline."""
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def verify_file(path: Path) -> str:
    """Check the stored ``sha256`` of a split file; return it. Raises ``ValueError`` on mismatch."""
    doc = json.loads(path.read_bytes().decode("utf-8"))
    if doc.get("sha256") != document_hash(doc):
        raise ValueError(f"{path}: stored sha256 does not match its content")
    return doc["sha256"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="dataset root (HSS-IAD)")
    ap.add_argument("--config", type=Path, default=Path("configs/round0.yaml"))
    ap.add_argument("--groups", type=Path, help="near_duplicate_groups.json from task #6")
    ap.add_argument("--no-group-list", action="store_true", help="explicitly run without groups")
    ap.add_argument("--out", type=Path, default=Path("split.json"))
    args = ap.parse_args(argv)

    try:
        doc = build_split(args.data, args.config, args.groups, no_group_list=args.no_group_list)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    text = render(doc)
    existing = None
    if args.out.exists():
        existing = args.out.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if existing is not None and existing != text:
        sys.exit(
            f"error: {args.out} exists and differs from the new result. The split is frozen "
            "(plan 7.2): never regenerate it after results exist; changes need a plan 14 entry."
        )
    args.out.write_bytes(text.encode("utf-8"))
    print(f"wrote {args.out} sha256={doc['sha256']}")
    for r in doc["strata"]:
        print(f"  {r['class']}/{r['label']}: n={r['n']} dev={r['dev']} holdout={r['holdout']}")


if __name__ == "__main__":
    main()
