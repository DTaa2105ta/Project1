"""File counting, comparison and cost estimate for the Modal Volume check (task #14).

Standard library only, so the same function runs on the local disk and inside the Modal
container (see ``modal_jobs/hello_gpu.py``) and the two results can be compared.

Counting rule (identical on both sides): every regular file under ``<root>/Casting_class*/`` whose
name does not start with ``.``, grouped by its directory relative to the class directory
(forward slashes, e.g. ``test/good``; files directly in the class directory use ``.``).

Cost convention: ``gpu_hours = seconds / 3600``; ``usd = seconds * price_per_second``. Only the
GPU line of the Modal bill is estimated; CPU and memory lines are not (the Modal dashboard shows
the actual bill).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

CLASSES = ("Casting_class1", "Casting_class2", "Casting_class3")

# GPU price used for the estimate. Source: https://modal.com/pricing, read 2026-11-25
# (the page shows no effective date). T4 is the smallest GPU that works for a hello job.
GPU_NAME = "T4"
GPU_USD_PER_SECOND = 0.000164

# Owner budget cap for task #14 (issue #14, Constraints), counted against the $50 project cap.
JOB_CAP_USD = 0.50
# Hard upper bound on the job timeout implied by the cap: cap / price per hour, in seconds.
MAX_TIMEOUT_S = int(JOB_CAP_USD / GPU_USD_PER_SECOND)
# A hello job needs seconds; 10 minutes is generous and always below the cap-derived bound.
JOB_TIMEOUT_S = min(600, MAX_TIMEOUT_S)

Counts = dict[str, dict[str, int]]


def count_tree(root: Path) -> Counts:
    """Return ``{class: {subdir: file_count}}`` for the three Casting classes under ``root``.

    A class directory that does not exist gives an empty dict for that class.
    """
    root = Path(root)
    out: Counts = {}
    for cls in CLASSES:
        per_dir: dict[str, int] = {}
        cdir = root / cls
        if cdir.is_dir():
            for p in cdir.rglob("*"):
                if p.is_file() and not p.name.startswith("."):
                    rel = p.parent.relative_to(cdir).as_posix()
                    per_dir[rel] = per_dir.get(rel, 0) + 1
        out[cls] = dict(sorted(per_dir.items()))
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compare_counts(local: Counts, remote: Counts) -> list[dict]:
    """One row per (class, subdir) present on either side; ``ok`` iff the counts are equal."""
    rows = []
    for cls in CLASSES:
        l_dirs, r_dirs = local.get(cls, {}), remote.get(cls, {})
        for sub in sorted(set(l_dirs) | set(r_dirs)):
            n_l, n_r = l_dirs.get(sub, 0), r_dirs.get(sub, 0)
            rows.append(
                {"class": cls, "subdir": sub, "local": n_l, "remote": n_r, "ok": n_l == n_r}
            )
    return rows


def render_table(rows: list[dict]) -> str:
    """Markdown table of ``compare_counts`` rows plus a total line."""
    lines = ["| class | subdir | local | volume | match |", "|---|---|---:|---:|---|"]
    for r in rows:
        mark = "yes" if r["ok"] else "**NO**"
        lines.append(f"| {r['class']} | {r['subdir']} | {r['local']} | {r['remote']} | {mark} |")
    tot_l = sum(r["local"] for r in rows)
    tot_r = sum(r["remote"] for r in rows)
    lines.append(f"| **total** | | {tot_l} | {tot_r} | {'yes' if tot_l == tot_r else '**NO**'} |")
    return "\n".join(lines)


def estimate_cost(seconds: float, price_per_second: float = GPU_USD_PER_SECOND) -> dict:
    """GPU-hours and USD for ``seconds`` of GPU time (see module docstring for the convention)."""
    return {"seconds": seconds, "gpu_hours": seconds / 3600, "usd": seconds * price_per_second}
