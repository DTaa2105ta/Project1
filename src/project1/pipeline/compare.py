"""Paired comparison of two run-ids on the same dev images (plan section 14, 2026-11-26).

``python -m project1.compare --run-a <A> --run-b <B>`` reads both runs through the same contract
readers as ``project1.score_cell`` (scores, 256 x 256 maps, training metadata, dev masks) and
reports, for every co-primary metric, A, B and ``A - B`` with 95% percentile bootstrap intervals.
The comparison is **paired**: every replicate resamples the same images for A and for B
(``project1.stats.stratified_resample_indices``, stratified good / defective), exactly as
``project1.stats.paired_bootstrap_diff``; this module only spreads the replicates over processes
(``--workers``; results are identical for any number of workers, which a test checks).

Conventions: pooled 3-class scope only (per-class numbers are descriptive and stay in the
score_cell report); seed ``score_cell.BOOTSTRAP_SEED``; ``DEFAULT_N_REPLICATES`` replicates; the
image-level metrics are computed for every aggregation of the config, the pixel metrics once (they
do not depend on the aggregation). "Evidence" for a metric means the interval of ``A - B``
excludes 0 (``BootstrapCI.excludes_zero``); for FNR a negative difference is the better one.
Whether a difference counts for a kaizen round is decided by that round's registration (plan
section 14), not here. Outputs: ``reports/compare/<A>__vs__<B>.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from project1.core.metrics import au_pro, fnr_at_fpr, i_auroc
from project1.core.stats import (
    CONFIDENCE_LEVEL,
    DEFAULT_N_REPLICATES,
    PairedBootstrapDiff,
    _summarise,
    stratified_resample_indices,
)

KIND_I_AUROC, KIND_FNR, KIND_AU_PRO = "I-AUROC", "FNR@FPR", "AU-PRO"
DEFAULT_OUT = Path("reports/compare")


@dataclass(frozen=True)
class Spec:
    """One metric to compare: ``kind``, its parameter (FPR target or FPR limit), aggregation."""

    kind: str
    param: float | None = None
    aggregation: str | None = None  # image-level metrics only

    @property
    def name(self) -> str:
        if self.kind == KIND_I_AUROC:
            return KIND_I_AUROC
        if self.kind == KIND_FNR:
            return f"FNR@FPR@{self.param:g}"
        return f"AU-PRO@{self.param:.2f}"

    @property
    def lower_is_better(self) -> bool:
        return self.kind == KIND_FNR


@dataclass(frozen=True)
class Side:
    """The arrays of one run, in the shared image order."""

    scores: dict[str, np.ndarray]
    maps: np.ndarray
    masks: np.ndarray


def evaluate(spec: Spec, side: Side, labels: np.ndarray, rows: np.ndarray | None = None) -> float:
    """``spec`` on the images ``rows`` of ``side`` (all images when ``rows`` is None)."""
    sel = slice(None) if rows is None else rows
    y = labels[sel]
    if spec.kind == KIND_I_AUROC:
        return float(i_auroc(side.scores[spec.aggregation][sel], y))
    if spec.kind == KIND_FNR:
        return float(fnr_at_fpr(side.scores[spec.aggregation][sel], y, spec.param).fnr)
    if spec.kind == KIND_AU_PRO:
        return float(au_pro(side.maps[sel], side.masks[sel], spec.param))
    raise ValueError(f"unknown metric kind {spec.kind!r}")


_STATE: tuple[Side, Side, np.ndarray, np.ndarray] | None = None  # set per worker


def _init(a: Side, b: Side, labels: np.ndarray, rows: np.ndarray) -> None:
    global _STATE
    _STATE = (a, b, labels, rows)


def _chunk(task: tuple[Spec, int, int]) -> tuple[np.ndarray, np.ndarray]:
    spec, start, stop = task
    a, b, labels, rows = _STATE
    va = np.array([evaluate(spec, a, labels, rows[r]) for r in range(start, stop)])
    vb = np.array([evaluate(spec, b, labels, rows[r]) for r in range(start, stop)])
    return va, vb


def paired_diffs(
    specs: Sequence[Spec],
    a: Side,
    b: Side,
    labels: np.ndarray,
    *,
    seed: int,
    n_replicates: int = DEFAULT_N_REPLICATES,
    workers: int = 1,
    chunk: int = 50,
) -> dict[Spec, PairedBootstrapDiff]:
    """``paired_bootstrap_diff`` of every spec, with the replicates spread over ``workers``."""
    labels = np.asarray(labels)
    rows = stratified_resample_indices(labels, n_replicates, seed)
    bounds = [(s, min(s + chunk, n_replicates)) for s in range(0, n_replicates, chunk)]
    tasks = [(spec, start, stop) for spec in specs for start, stop in bounds]
    if workers <= 1:
        _init(a, b, labels, rows)
        parts = [_chunk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(a, b, labels, rows)) as ex:
            parts = list(ex.map(_chunk, tasks))
    out: dict[Spec, PairedBootstrapDiff] = {}
    for i, spec in enumerate(specs):
        mine = parts[i * len(bounds) : (i + 1) * len(bounds)]
        va = np.concatenate([p[0] for p in mine])
        vb = np.concatenate([p[1] for p in mine])
        est_a, est_b = evaluate(spec, a, labels), evaluate(spec, b, labels)
        args = (n_replicates, CONFIDENCE_LEVEL, seed)
        out[spec] = PairedBootstrapDiff(
            a=_summarise(est_a, va, *args, "data_a"),
            b=_summarise(est_b, vb, *args, "data_b"),
            diff=_summarise(est_a - est_b, va - vb, *args, "the difference"),
        )
    return out


def specs_from_config(config: object) -> list[Spec]:
    """Image-level metrics for every aggregation, then AU-PRO at each limit of ``selection``."""
    specs = [Spec(KIND_I_AUROC, None, agg) for agg in config.aggregations]
    specs += [Spec(KIND_FNR, t, agg) for agg in config.aggregations for t in config.fpr_targets]
    limits = sorted(
        float(m.split("@", 1)[1]) for m in config.selection.metrics if m.startswith("AU-PRO@")
    )
    return specs + [Spec(KIND_AU_PRO, limit) for limit in limits]


def _ci(c) -> str:
    return f"{c.estimate:.4f} [{c.lower:.4f}, {c.upper:.4f}]"


def verdict(spec: Spec, d: PairedBootstrapDiff) -> str:
    if not d.diff.excludes_zero:
        return "no evidence (CI of A-B contains 0)"
    better = (d.diff.upper < 0) if spec.lower_is_better else (d.diff.lower > 0)
    return "A better" if better else "A worse"


def render(run_a: str, run_b: str, n: tuple[int, int], seed: int, results: dict) -> str:
    lines = [
        f"# Paired comparison: `{run_a}` (A) vs `{run_b}` (B)",
        "",
        "Generated by `python -m project1.compare`; do not edit by hand. Every number is [M], "
        f"dev images only, pooled 3 classes ({n[0]} good, {n[1]} defective), the same images for "
        f"A and B. Cells: `estimate [95% CI]`, percentile bootstrap, "
        f"{next(iter(results.values())).diff.n_replicates} paired replicates, seed {seed}, "
        "stratified good / defective. Whether a difference counts for a kaizen round is decided by "
        "that round's registration in plan section 14. FNR: lower is better.",
        "",
        "| metric | aggregation | A | B | A - B | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for spec, d in results.items():
        agg = spec.aggregation or "(pixel, all)"
        row = f"| {spec.name} | {agg} | {_ci(d.a)} | {_ci(d.b)} | {_ci(d.diff)} |"
        lines.append(f"{row} {verdict(spec, d)} |")
    return "\n".join(lines) + "\n"


def compare(
    run_a: str,
    run_b: str,
    *,
    attempt_a: int,
    attempt_b: int,
    config_path: Path,
    split_path: Path,
    data_root: Path,
    runs_root: Path,
    out: Path,
    workers: int,
) -> Path:
    from project1.core.config import load_config
    from project1.pipeline import score_cell as sc  # imports MLflow; kept out of the CPU tests

    config = load_config(config_path)
    kw = dict(config=config, split_path=split_path, data_root=data_root, runs_root=runs_root)
    ia = sc.load_inputs(run_a, attempt_a, config.aggregations, **kw)
    ib = sc.load_inputs(run_b, attempt_b, config.aggregations, **kw)
    if ia.image_ids != ib.image_ids or not np.array_equal(ia.labels, ib.labels):
        raise ValueError("the two runs do not cover the same dev images with the same labels")
    if ia.maps.shape != ib.maps.shape:
        raise ValueError(f"map grids differ: {ia.maps.shape} vs {ib.maps.shape}")
    a = Side(ia.scores, ia.maps, ia.masks)
    b = Side(ib.scores, ib.maps, ia.masks)  # the same masks, read once per run
    results = paired_diffs(
        specs_from_config(config), a, b, ia.labels, seed=sc.BOOTSTRAP_SEED, workers=workers
    )
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{run_a}__vs__{run_b}"
    n = (int((ia.labels == 0).sum()), int((ia.labels == 1).sum()))
    md = stem.with_suffix(".md")
    md.write_text(render(run_a, run_b, n, sc.BOOTSTRAP_SEED, results), encoding="utf-8")
    doc = {
        "run_a": run_a,
        "run_b": run_b,
        "attempt_a": attempt_a,
        "attempt_b": attempt_b,
        "resolution_a": ia.resolution,
        "resolution_b": ib.resolution,
        "config_hash": ia.config_hash,
        "split_hash": ia.split_hash,
        "seed": sc.BOOTSTRAP_SEED,
        "n_good": n[0],
        "n_defective": n[1],
        "rows": [
            {"metric": s.name, "aggregation": s.aggregation, **asdict(d), "verdict": verdict(s, d)}
            for s, d in results.items()
        ],
    }
    stem.with_suffix(".json").write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return md


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m project1.compare")
    p.add_argument("--run-a", required=True)
    p.add_argument("--run-b", required=True)
    p.add_argument("--attempt-a", type=int, default=1)
    p.add_argument("--attempt-b", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--config", type=Path, default=Path("configs/round0.yaml"))
    p.add_argument("--split", type=Path, default=Path("split.json"))
    p.add_argument("--data", type=Path, default=Path("HSS-IAD"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    md = compare(
        args.run_a,
        args.run_b,
        attempt_a=args.attempt_a,
        attempt_b=args.attempt_b,
        config_path=args.config,
        split_path=args.split,
        data_root=args.data,
        runs_root=args.runs_root,
        out=args.out,
        workers=args.workers,
    )
    print(f"wrote {md.as_posix()} and {md.with_suffix('.json').as_posix()}")
    print(md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
