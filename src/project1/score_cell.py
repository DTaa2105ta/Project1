"""One cell of the round-0 table: dev metrics with 95% bootstrap CIs for one run-id and aggregation.

Task #22. Two commands, CPU only::

    uv run python -m project1.score_cell score --run-id <id> --attempt <n> --aggregation <name>
    uv run python -m project1.score_cell report reports/score_cell reports/score_cell/report.md

``score`` reads ``scores.json`` and the maps of ``outputs/<run-id>/attempt-<n>/`` under the local
mirror ``runs/`` (``project1.contracts.paths.LOCAL_ROOT``) through the #47 readers only, the native
dev masks from ``HSS-IAD/`` (``project1.data.read_mask``, resized to the evaluation grid with
``project1.data.resize_mask(mask, MAP_GRID)``; ids from ``split.json``), and writes the metric table
``<out>/<run-id>/<aggregation>.{json,csv}`` (``project1.contracts.metric_table``). It also logs the
table to MLflow (``project1.tracking.track_run``, run_kind ``metrics``).

Metrics are computed only by ``project1.metrics`` inside ``project1.stats.bootstrap_ci``
(``DEFAULT_N_REPLICATES`` replicates, ``CONFIDENCE_LEVEL``, seed ``BOOTSTRAP_SEED``); nothing here
computes a metric or resamples. Bootstrap statistic [A]: each replicate recomputes the whole metric
on the resampled images (stratified good / defective by ``bootstrap_ci``), the pixel thresholds of
recall by size included; a per-class row resamples within that class. Rows: the co-primary metrics
(``config.KNOWN_METRICS``; AU-PRO at the limit written in its name, one FNR@FPR row per entry of
``fpr_targets``), then the secondary P-AP and recall by size (one row per pixel FPR target of
``recall_by_size.pixel_fpr_targets`` and size group of ``SIZE_BIN_EDGES``, in patches of
``data.PATCH * MAP_GRID / resolutions[0]`` pixels: 392 px patch units on the 256 grid). Each metric
has a ``pooled`` row and one row per class (descriptive only). The pixel metrics do not depend on
the aggregation (plan 7.6): they are computed with the same seed in every cell, so the three tables
of a run-id carry identical pixel rows; ``report`` checks that.

``report`` reads every table under a directory, checks the JSON and the CSV agree, and writes a
Markdown report with the gate of plan section 14 (2026-11-26) computed by :func:`gate`. Output files
have no wall-clock time and no absolute path; equal inputs give byte-identical files.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from project1.config import KNOWN_METRICS, Config, config_hash, load_config
from project1.contracts import (
    LOCAL_ROOT,
    MAP_GRID,
    SCORES_FILE,
    ContractError,
    MetricRow,
    MetricTable,
    assert_dev_only,
    checkpoint_dir,
    metric_table_paths,
    output_dir,
    read_maps,
    read_metric_table,
    read_metric_table_csv,
    read_scores,
    read_train_metadata,
    write_metric_table,
)
from project1.contracts.metric_table import POOLED_SCOPE, SCOPES
from project1.contracts.paths import RUN_METADATA_FILE
from project1.data import PATCH, _split_samples, load_split, read_mask, resize_mask
from project1.metrics import au_pro, fnr_at_fpr, i_auroc, p_ap, recall_by_size_at_targets
from project1.metrics.secondary import SIZE_BIN_EDGES
from project1.smoke_test import git_state
from project1.stats import CONFIDENCE_LEVEL, DEFAULT_N_REPLICATES, bootstrap_ci

BOOTSTRAP_SEED = 0  # [A] PM; the same for every cell, never split.seed
GATE_I_AUROC_LOWER = 0.5  # plan section 14, 2026-11-26
GATE_AUPRO30_LOWER = 0.15  # plan section 14, 2026-11-26 [A]

I_AUROC, AU_PRO_LOW, AU_PRO_HIGH, FNR_AT_FPR = KNOWN_METRICS
P_AP = "P-AP"
RUN_KIND = "metrics"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path("configs/round0.yaml")
DEFAULT_SPLIT = Path("split.json")
DEFAULT_DATA = Path("HSS-IAD")
DEFAULT_OUT = Path("reports/score_cell")
DEFAULT_MLFLOW = Path("mlruns") / "runs"  # tracking.LOCAL_ROOT / name of tracking.RUNS_DIR

NOTE_DESCRIPTIVE = "descriptive only"
NOTE_SECONDARY = "secondary, not used for selection"
NOTE_PIXEL_FPR = "pixel-level FPR, not the image-level FPR of O7"
NOTE_SEP = "; "
EMPTY = "n/a"


def recall_patch_size(config: Config) -> float:
    """Patch side in pixels of the evaluation grid: ``PATCH * MAP_GRID / resolutions[0]``."""
    return PATCH * MAP_GRID / config.resolutions[0]


def au_pro_limit(name: str) -> float:
    """The FPR limit written in an AU-PRO metric name (``AU-PRO@0.30`` -> 0.3)."""
    return float(name.rpartition("@")[2])


def fnr_name(target: float) -> str:
    return f"{FNR_AT_FPR}@{target!r}"


def recall_name(target: float, low: float, high: float) -> str:
    return f"recall@pixel-FPR{target!r}/size{low:g}-{high:g}"


def recall_label(target: float, primary: bool) -> str:
    return f"pixel-FPR {target * 100:g}%" + (" (primary)" if primary else "")


@dataclass(frozen=True)
class CellInputs:
    """Everything one cell needs, in the row order of ``scores.json`` (sorted image ids)."""

    run_id: str
    resolution: int
    config_hash: str
    split_hash: str
    aggregation: str
    training_seed: int
    submodule_commit: str
    image_ids: list[str]
    classes: np.ndarray  # class name per image
    labels: np.ndarray  # 0 good, 1 defective
    scores: np.ndarray  # image score under ``aggregation``
    maps: np.ndarray  # (n, MAP_GRID, MAP_GRID) float32
    masks: np.ndarray  # (n, MAP_GRID, MAP_GRID) uint8, native masks resized to MAP_GRID


def dev_masks(data_root: Path, split_doc: dict, image_ids: Sequence[str]) -> np.ndarray:
    """Native dev masks resized to ``MAP_GRID`` (zeros for good images), in ``image_ids`` order."""
    samples = {s.id: s for s in _split_samples(Path(data_root), split_doc, "dev")}
    masks = np.zeros((len(image_ids), MAP_GRID, MAP_GRID), dtype=np.uint8)
    for i, image_id in enumerate(image_ids):
        if image_id not in samples:
            raise ContractError(f"{image_id}: not a dev image of split.json")
        if samples[image_id].mask_path is not None:
            masks[i] = resize_mask(read_mask(samples[image_id].mask_path), MAP_GRID)
    return masks


def load_inputs(
    run_id: str,
    attempt: int,
    aggregation: str,
    *,
    config: Config,
    split_path: Path,
    data_root: Path,
    runs_root: Path,
) -> CellInputs:
    """Read scores, maps, training metadata and masks of one cell through the contract readers."""
    if aggregation not in config.aggregations:
        raise ValueError(
            f"aggregation {aggregation!r} is not in the config's {config.aggregations}"
        )
    doc = load_split(split_path)
    chash, shash = config_hash(config), doc["sha256"]
    directory = output_dir(run_id, attempt, runs_root)
    scores = read_scores(directory / SCORES_FILE, split=doc, config_hash=chash, split_hash=shash)
    maps = read_maps(directory, split=doc, config_hash=chash, split_hash=shash)
    ids = scores.image_ids()
    assert_dev_only(ids, doc, source=f"{directory / SCORES_FILE}")
    if maps.index.image_ids != ids:
        raise ContractError(f"{directory}: the image ids of the maps and of the scores differ")
    for found in (scores, maps.index):
        if found.run_id != run_id or found.resolution != scores.resolution:
            raise ContractError(f"{directory}: run_id or resolution differs between the files")
    meta = read_train_metadata(
        checkpoint_dir(run_id, runs_root) / RUN_METADATA_FILE, config_hash=chash, split_hash=shash
    )
    return CellInputs(
        run_id=run_id,
        resolution=scores.resolution,
        config_hash=chash,
        split_hash=shash,
        aggregation=aggregation,
        training_seed=meta.seed,
        submodule_commit=meta.submodule_commit,
        image_ids=ids,
        classes=np.array([r.class_ for r in scores.rows]),
        labels=scores.labels_array(),
        scores=scores.scores_array(aggregation),
        maps=np.asarray(maps.maps),
        masks=dev_masks(data_root, doc, ids),
    )


@dataclass(frozen=True)
class _Scope:
    name: str
    labels: np.ndarray
    scores: np.ndarray
    pixels: tuple[np.ndarray, np.ndarray, np.ndarray]  # maps, masks, image positions
    seed: int
    n_replicates: int

    def ci(self, metric_fn: Callable[[object, np.ndarray], float], data: object):
        return bootstrap_ci(
            metric_fn,
            data,
            self.labels,
            n_replicates=self.n_replicates,
            confidence_level=CONFIDENCE_LEVEL,
            seed=self.seed,
        )

    def row(self, metric: str, ci=None, notes: Sequence[str] = (), **extra) -> MetricRow:
        if self.name != POOLED_SCOPE:
            notes = (*notes, NOTE_DESCRIPTIVE)
        values = {}
        if ci is not None:
            values = {"estimate": ci.estimate, "ci_lower": ci.lower, "ci_upper": ci.upper}
        return MetricRow(
            metric=metric,
            scope=self.name,
            n_good=int(np.count_nonzero(self.labels == 0)),
            n_defective=int(np.count_nonzero(self.labels == 1)),
            note=NOTE_SEP.join(notes),
            **values,
            **extra,
        )


def _scope_rows(scope: _Scope, config: Config) -> list[MetricRow]:
    """Rows of one scope: co-primary metrics in ``KNOWN_METRICS`` order, then the secondary ones."""
    rows: list[MetricRow] = []
    for name in KNOWN_METRICS:
        if name == I_AUROC:
            rows.append(scope.row(name, scope.ci(i_auroc, scope.scores)))
        elif name in (AU_PRO_LOW, AU_PRO_HIGH):
            limit = au_pro_limit(name)
            fn = lambda d, _y, lim=limit: au_pro(d[0], d[1], lim)  # noqa: E731
            rows.append(scope.row(name, scope.ci(fn, scope.pixels)))
        else:
            for target in config.fpr_targets:
                fn = lambda d, y, t=target: fnr_at_fpr(d, y, t).fnr  # noqa: E731
                achieved = fnr_at_fpr(scope.scores, scope.labels, target).fpr
                note = f"image-level FPR target {target!r}"
                rows.append(
                    scope.row(
                        fnr_name(target), scope.ci(fn, scope.scores), [note], achieved_fpr=achieved
                    )
                )
    rows.append(
        scope.row(P_AP, scope.ci(lambda d, _y: p_ap(d[0], d[1]), scope.pixels), [NOTE_SECONDARY])
    )
    return rows + _recall_rows(scope, config)


def _recall_rows(scope: _Scope, config: Config) -> list[MetricRow]:
    """One row per (pixel FPR target, size group); each replicate is computed once and reused."""
    targets = list(config.recall_by_size.pixel_fpr_targets)
    patch = recall_patch_size(config)
    cache: dict[bytes, list] = {}

    def results(d: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list:
        key = np.ascontiguousarray(d[2]).tobytes()  # the image positions of this replicate
        if key not in cache:
            cache[key] = recall_by_size_at_targets(d[0], d[1], targets, patch, SIZE_BIN_EDGES)
        return cache[key]

    rows = []
    for t, at_target in enumerate(results(scope.pixels)):
        for g, group in enumerate(at_target.recall_by_size.groups):
            name = recall_name(at_target.pixel_fpr_target, group.low, group.high)
            notes = [
                recall_label(at_target.pixel_fpr_target, t == 0),
                NOTE_PIXEL_FPR,
                f"size [{group.low:g}, {group.high:g}) patches of {patch!r} px",
                NOTE_SECONDARY,
            ]
            ci = None
            if group.n_regions:
                fn = lambda d, _y, t=t, g=g: results(d)[t].recall_by_size.groups[g].recall  # noqa: E731
                ci = scope.ci(fn, scope.pixels)
            else:
                notes.insert(0, "no region in this group")
            rows.append(scope.row(name, ci, notes, n_regions=group.n_regions))
    return rows


def cell_table(
    inputs: CellInputs,
    config: Config,
    *,
    seed: int = BOOTSTRAP_SEED,
    n_replicates: int = DEFAULT_N_REPLICATES,
) -> MetricTable:
    """The metric table of one cell: every row of the pooled scope, then of each class."""
    rows: list[MetricRow] = []
    positions = np.arange(len(inputs.image_ids))
    for name in SCOPES:
        sel = positions if name == POOLED_SCOPE else np.flatnonzero(inputs.classes == name)
        if sel.size == 0:
            continue
        scope = _Scope(
            name=name,
            labels=inputs.labels[sel],
            scores=inputs.scores[sel],
            pixels=(inputs.maps[sel], inputs.masks[sel], sel),
            seed=seed,
            n_replicates=n_replicates,
        )
        rows += _scope_rows(scope, config)
    return MetricTable(
        run_id=inputs.run_id,
        resolution=inputs.resolution,
        aggregation=inputs.aggregation,
        config_hash=inputs.config_hash,
        split_hash=inputs.split_hash,
        rows=rows,
    )


def mlflow_params(attempt: int, seed: int, n_replicates: int) -> dict[str, object]:
    """Extra MLflow params of a metrics run (the training seed is the required param ``seed``)."""
    return {
        "bootstrap_seed": seed,
        "bootstrap_replicates": n_replicates,
        "confidence_level": CONFIDENCE_LEVEL,
        "inference_attempt": attempt,
    }


def score(
    run_id: str,
    attempt: int,
    aggregation: str,
    *,
    config_path: Path = DEFAULT_CONFIG,
    split_path: Path = DEFAULT_SPLIT,
    data_root: Path = DEFAULT_DATA,
    runs_root: Path = Path(LOCAL_ROOT),
    out: Path = DEFAULT_OUT,
    tracking_path: Path = DEFAULT_MLFLOW,
    seed: int = BOOTSTRAP_SEED,
    n_replicates: int = DEFAULT_N_REPLICATES,
) -> tuple[MetricTable, str]:
    """Compute, write and log one cell; return the table and the MLflow run id.

    The table files are written inside the MLflow run, so a failed write ends the run FAILED.
    """
    from project1.tracking import track_run  # mlflow is imported only when a run is logged

    config = load_config(config_path)
    inputs = load_inputs(
        run_id,
        attempt,
        aggregation,
        config=config,
        split_path=split_path,
        data_root=data_root,
        runs_root=runs_root,
    )
    for path in metric_table_paths(out, run_id, aggregation):
        if path.exists():
            raise ContractError(
                f"{path}: file already exists; a contract file is never overwritten"
            )
    table = cell_table(inputs, config, seed=seed, n_replicates=n_replicates)
    commit, dirty = git_state(REPO_ROOT)
    with track_run(
        tracking_path=tracking_path,
        run_id=run_id,
        run_kind=RUN_KIND,
        config=config,
        split_path=split_path,
        seed=inputs.training_seed,
        resolution=inputs.resolution,
        submodule_commit=inputs.submodule_commit,
        git_commit=commit,
        git_dirty=dirty,
        aggregation=aggregation,
        extra_params=mlflow_params(attempt, seed, n_replicates),
    ) as run:
        write_metric_table(out, table)
        for row in table.rows:
            if row.estimate is not None:
                run.log_metric(
                    row.metric,
                    row.estimate,
                    lower=row.ci_lower,
                    upper=row.ci_upper,
                    scope=row.scope,
                )
    return table, run.mlflow_run_id


# ---- report ----


@dataclass(frozen=True)
class Gate:
    """The gate of plan section 14 (2026-11-26) for one run-id."""

    i_auroc_lower: dict[str, float]  # pooled I-AUROC ci_lower by aggregation
    aupro_lower: float  # pooled AU-PRO@0.30 ci_lower (the same in every aggregation)

    @property
    def passed(self) -> bool:
        i_auroc_ok = any(v > GATE_I_AUROC_LOWER for v in self.i_auroc_lower.values())
        return i_auroc_ok and self.aupro_lower > GATE_AUPRO30_LOWER


def pixel_rows(table: MetricTable) -> list[MetricRow]:
    """The rows that do not depend on the aggregation (AU-PRO, P-AP, recall by size)."""
    return [
        r for r in table.rows if r.metric != I_AUROC and not r.metric.startswith(FNR_AT_FPR + "@")
    ]


def gate(tables: Sequence[MetricTable]) -> Gate:
    """Gate values from the tables of one run-id (one per aggregation); pixel rows must agree."""
    if not tables:
        raise ValueError("no metric table to compute the gate from")
    for other in tables[1:]:
        if pixel_rows(other) != pixel_rows(tables[0]):
            raise ContractError(
                f"{other.run_id}: the pixel rows of {other.aggregation!r} differ from those of "
                f"{tables[0].aggregation!r}; they must not depend on the aggregation"
            )
    return Gate(
        i_auroc_lower={t.aggregation: t.row(I_AUROC).ci_lower for t in tables},
        aupro_lower=tables[0].row(AU_PRO_HIGH).ci_lower,
    )


def read_tables(tables_dir: Path, config: Config, split_hash: str) -> dict[str, list[MetricTable]]:
    """Every table under ``tables_dir``, by run-id, in config aggregation order; JSON == CSV."""
    chash = config_hash(config)
    out: dict[str, list[MetricTable]] = {}
    for run_dir in sorted(p for p in Path(tables_dir).iterdir() if p.is_dir()):
        tables = []
        for aggregation in config.aggregations:
            json_path, csv_path = metric_table_paths(tables_dir, run_dir.name, aggregation)
            if not json_path.exists():
                continue
            table = read_metric_table(json_path, config_hash=chash, split_hash=split_hash)
            if read_metric_table_csv(csv_path, config_hash=chash, split_hash=split_hash) != table:
                raise ContractError(f"{csv_path}: content differs from {json_path.name}")
            if table.run_id != run_dir.name or table.aggregation != aggregation:
                raise ContractError(f"{json_path}: run_id or aggregation differs from the path")
            tables.append(table)
        if tables:
            out[run_dir.name] = tables
    if not out:
        raise ContractError(f"{tables_dir}: no metric table found")
    return out


def _num(value: float | None) -> str:
    return EMPTY if value is None else f"{value:.4f}"


def _cell_text(row: MetricRow) -> str:
    if row.estimate is None:
        return EMPTY
    return f"{_num(row.estimate)} [{_num(row.ci_lower)}, {_num(row.ci_upper)}]"


def gate_lines(g: Gate) -> list[str]:
    """The generated gate verdict and the rule with every value used."""
    verdict = "PASS" if g.passed else "FAIL"
    lowers = ", ".join(
        f"{agg} {v!r} ({'>' if v > GATE_I_AUROC_LOWER else 'not >'} {GATE_I_AUROC_LOWER!r})"
        for agg, v in g.i_auroc_lower.items()
    )
    aupro_cmp = ">" if g.aupro_lower > GATE_AUPRO30_LOWER else "not >"
    return [
        f"**Gate of plan section 14 (2026-11-26): {verdict}** [M].",
        "",
        f"Rule: PASS iff (pooled {I_AUROC} ci_lower > GATE_I_AUROC_LOWER for at least one "
        f"aggregation) AND (pooled {AU_PRO_HIGH} ci_lower > GATE_AUPRO30_LOWER), else FAIL. "
        f"Values used: GATE_I_AUROC_LOWER = {GATE_I_AUROC_LOWER!r}, GATE_AUPRO30_LOWER = "
        f"{GATE_AUPRO30_LOWER!r} [A] (`score_cell.py`); pooled {I_AUROC} ci_lower: {lowers}; "
        f"pooled {AU_PRO_HIGH} ci_lower {g.aupro_lower!r} ({aupro_cmp} {GATE_AUPRO30_LOWER!r}).",
    ]


def _metric_table_lines(tables: Sequence[MetricTable], scope: str) -> list[str]:
    aggs = [t.aggregation for t in tables]
    lines = [
        "| metric | " + " | ".join(aggs) + " | achieved FPR | n_good | n_defective | n_regions | "
        "note |",
        "|---|" + "---|" * len(aggs) + "---|---|---|---|---|",
    ]
    for row in (r for r in tables[0].rows if r.scope == scope):
        same = [t.row(row.metric, scope) for t in tables]
        cells = " | ".join(_cell_text(r) for r in same)
        fpr = ""
        if row.achieved_fpr is not None:
            fpr = " / ".join(_num(r.achieved_fpr) for r in same)
        regions = "" if row.n_regions is None else str(row.n_regions)
        lines.append(
            f"| {row.metric} | {cells} | {fpr} | {row.n_good} | {row.n_defective} | {regions} | "
            f"{row.note} |"
        )
    return lines


def render_report(tables_by_run: dict[str, list[MetricTable]], config: Config) -> str:
    """The Markdown report (UTF-8 text, LF)."""
    out = [
        "# Score cell: dev metrics with 95% bootstrap CIs (#22)",
        "",
        "Generated by `uv run python -m project1.score_cell report reports/score_cell "
        "reports/score_cell/report.md` from the metric tables `<run-id>/<aggregation>.{json,csv}` "
        "next to this file. Do not edit by hand.",
        "",
        f"Every number is [M], on **dev** images only. Cells read `estimate [ci_lower, ci_upper]`: "
        f"percentile bootstrap, confidence {CONFIDENCE_LEVEL!r}, {DEFAULT_N_REPLICATES} "
        f"replicates, seed `BOOTSTRAP_SEED` = {BOOTSTRAP_SEED}, stratified good / defective. "
        "Pooled 3-class numbers are the meaningful ones; per-class numbers are descriptive only. "
        "P-AP and recall by size are secondary and never used for selection. Pixel metrics are on "
        f"the {MAP_GRID} x {MAP_GRID} grid; recall-by-size sizes are in patches of "
        f"{recall_patch_size(config)!r} px (392 px patch units). The achieved FPR column gives one "
        "value per aggregation, in column order.",
    ]
    for run_id, tables in tables_by_run.items():
        out += ["", f"## {run_id} (resolution {tables[0].resolution})", ""]
        out += gate_lines(gate(tables))
        for scope in SCOPES:
            if not any(r.scope == scope for r in tables[0].rows):
                continue
            title = "Pooled, 3 classes" if scope == POOLED_SCOPE else f"{scope} (descriptive only)"
            out += ["", f"### {title}", "", *_metric_table_lines(tables, scope)]
    return "\n".join(out) + "\n"


def report(tables_dir: Path, out_md: Path, *, config_path: Path, split_path: Path) -> Gate | None:
    """Write the report; return the gate of the only run-id (``None`` with several run-ids)."""
    config = load_config(config_path)
    tables = read_tables(tables_dir, config, load_split(split_path)["sha256"])
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_bytes(render_report(tables, config).encode("utf-8"))
    return gate(next(iter(tables.values()))) if len(tables) == 1 else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m project1.score_cell")
    sub = parser.add_subparsers(dest="command", required=True)
    sc = sub.add_parser("score", help="metrics with bootstrap CIs of one run-id and aggregation")
    sc.add_argument("--run-id", required=True)
    sc.add_argument("--attempt", required=True, type=int)
    sc.add_argument("--aggregation", required=True)
    sc.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sc.add_argument("--runs-root", type=Path, default=Path(LOCAL_ROOT))
    sc.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sc.add_argument("--mlflow", type=Path, default=DEFAULT_MLFLOW)
    rp = sub.add_parser("report", help="the Markdown report and the gate")
    rp.add_argument("tables_dir", type=Path)
    rp.add_argument("out_md", type=Path)
    for p in (sc, rp):
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    args = parser.parse_args(argv)
    if args.command == "score":
        table, mlflow_run_id = score(
            args.run_id,
            args.attempt,
            args.aggregation,
            config_path=args.config,
            split_path=args.split,
            data_root=args.data,
            runs_root=args.runs_root,
            out=args.out,
            tracking_path=args.mlflow,
        )
        paths = metric_table_paths(args.out, table.run_id, table.aggregation)
        print("wrote " + " and ".join(p.as_posix() for p in paths))
        print(f"MLflow run {mlflow_run_id} (run_kind {RUN_KIND}, aggregation {args.aggregation})")
        return 0
    result = report(args.tables_dir, args.out_md, config_path=args.config, split_path=args.split)
    print(f"wrote {args.out_md.as_posix()}")
    if result is not None:
        print(gate_lines(result)[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
