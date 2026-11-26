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
the aggregation (plan 7.6): ``score`` takes ``--aggregation`` once or several times, bootstraps the
pixel metrics once per run-id and repeats them unchanged in every aggregation table (a separate
run per aggregation gives the same rows: same seed, same data); ``report`` checks that.

Speed: every bootstrap is an independent :class:`Job` (one ``bootstrap_ci`` call with
``BOOTSTRAP_SEED``; recall by size is one job per scope so its replicate cache is shared), run in
``--workers`` processes; the values do not depend on the number of workers. Before the first
bootstrap, ``score`` prints every point estimate with the seconds one evaluation took and an ETA
(``--eta-only`` stops there and writes nothing); then each CI as soon as it is done, co-primary
metrics first.

``report`` reads every table under a directory, checks the JSON and the CSV agree, and writes a
Markdown report with the gate of plan section 14 (2026-11-26) computed by :func:`gate`. Output files
have no wall-clock time and no absolute path; equal inputs give byte-identical files.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from project1.core.config import KNOWN_METRICS, Config, config_hash, load_config
from project1.core.contracts import (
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
from project1.core.contracts.metric_table import POOLED_SCOPE, SCOPES
from project1.core.contracts.paths import RUN_METADATA_FILE
from project1.core.data import PATCH, _split_samples, load_split, read_mask, resize_mask
from project1.core.metrics import au_pro, fnr_at_fpr, i_auroc, p_ap, recall_by_size_at_targets
from project1.core.metrics.secondary import SIZE_BIN_EDGES
from project1.core.stats import CONFIDENCE_LEVEL, DEFAULT_N_REPLICATES, bootstrap_ci
from project1.ops.git import git_state

BOOTSTRAP_SEED = 0  # [A] PM; the same for every cell, never split.seed
GATE_I_AUROC_LOWER = 0.5  # plan section 14, 2026-11-26
GATE_AUPRO30_LOWER = 0.15  # plan section 14, 2026-11-26 [A]

I_AUROC, AU_PRO_LOW, AU_PRO_HIGH, FNR_AT_FPR = KNOWN_METRICS
P_AP = "P-AP"
RUN_KIND = "metrics"
REPO_ROOT = Path(__file__).resolve().parents[3]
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
    """Everything the cells of one run-id need, in the row order of ``scores.json`` (sorted ids)."""

    run_id: str
    resolution: int
    config_hash: str
    split_hash: str
    aggregations: tuple[str, ...]
    training_seed: int
    submodule_commit: str
    image_ids: list[str]
    classes: np.ndarray  # class name per image
    labels: np.ndarray  # 0 good, 1 defective
    scores: dict[str, np.ndarray]  # image scores by aggregation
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
    aggregations: str | Sequence[str],
    *,
    config: Config,
    split_path: Path,
    data_root: Path,
    runs_root: Path,
) -> CellInputs:
    """Read scores, maps, training metadata and masks of one run-id through the contract readers.

    Every name in ``aggregations`` (one name or several) must be an entry of the config's
    ``aggregations``.
    """
    aggregations = (aggregations,) if isinstance(aggregations, str) else tuple(aggregations)
    for aggregation in aggregations:
        if aggregation not in config.aggregations:
            raise ValueError(
                f"aggregation {aggregation!r} is not in the config's {config.aggregations}"
            )
    if not aggregations or len(set(aggregations)) != len(aggregations):
        raise ValueError(f"aggregations must be distinct and non-empty, got {aggregations}")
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
        aggregations=aggregations,
        training_seed=meta.seed,
        submodule_commit=meta.submodule_commit,
        image_ids=ids,
        classes=np.array([r.class_ for r in scores.rows]),
        labels=scores.labels_array(),
        scores={a: scores.scores_array(a) for a in aggregations},
        maps=np.asarray(maps.maps),
        masks=dev_masks(data_root, doc, ids),
    )


# ---- jobs: one bootstrap_ci call (or, for recall by size, one scope) each ----

KIND_I_AUROC, KIND_FNR, KIND_AU_PRO, KIND_P_AP, KIND_RECALL = (
    "i_auroc",
    "fnr",
    "au_pro",
    "p_ap",
    "recall",
)
PRIMARY_KINDS = (KIND_I_AUROC, KIND_AU_PRO, KIND_FNR)
IMAGE_KINDS = (KIND_I_AUROC, KIND_FNR)  # depend on the aggregation; the others are pixel metrics


@dataclass(frozen=True)
class Job:
    """One independent unit of bootstrap work; picklable, so it can run in another process.

    Pixel jobs (AU-PRO, P-AP, recall by size) have ``aggregation`` ``None``: they are computed once
    per run-id and repeated unchanged in every aggregation table. ``param`` is the AU-PRO limit or
    the image-level FPR target.
    """

    scope: str
    kind: str
    aggregation: str | None = None
    param: float | None = None

    @property
    def label(self) -> str:
        name = {
            KIND_I_AUROC: I_AUROC,
            KIND_FNR: fnr_name(self.param) if self.param is not None else FNR_AT_FPR,
            KIND_AU_PRO: next(
                (n for n in (AU_PRO_LOW, AU_PRO_HIGH) if au_pro_limit(n) == self.param), ""
            ),
            KIND_P_AP: P_AP,
            KIND_RECALL: "recall by size (all groups)",
        }[self.kind]
        agg = f" [{self.aggregation}]" if self.aggregation else ""
        return f"{self.scope} {name}{agg}"


def plan_jobs(config: Config, scopes: Sequence[str], aggregations: Sequence[str]) -> list[Job]:
    """Every job, co-primary metrics first (pooled scope first), then the secondary ones."""
    primary: list[Job] = []
    secondary: list[Job] = []
    for scope in scopes:
        for name in KNOWN_METRICS:
            if name == I_AUROC:
                primary += [Job(scope, KIND_I_AUROC, a) for a in aggregations]
            elif name in (AU_PRO_LOW, AU_PRO_HIGH):
                primary.append(Job(scope, KIND_AU_PRO, None, au_pro_limit(name)))
            else:
                primary += [
                    Job(scope, KIND_FNR, a, t) for t in config.fpr_targets for a in aggregations
                ]
        secondary += [Job(scope, KIND_P_AP), Job(scope, KIND_RECALL)]
    return primary + secondary


@dataclass(frozen=True)
class _Work:
    """What a job reads: the arrays of the run-id and the frozen bootstrap settings."""

    classes: np.ndarray
    labels: np.ndarray
    scores: dict[str, np.ndarray]
    maps: np.ndarray
    masks: np.ndarray
    pixel_fpr_targets: tuple[float, ...]
    patch_size: float
    seed: int
    n_replicates: int

    def positions(self, scope: str) -> np.ndarray:
        everything = np.arange(len(self.labels))
        return everything if scope == POOLED_SCOPE else np.flatnonzero(self.classes == scope)

    def recall_results(self, d: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list:
        return recall_by_size_at_targets(
            d[0], d[1], list(self.pixel_fpr_targets), self.patch_size, SIZE_BIN_EDGES
        )


_WORK: _Work | None = None  # set in each worker process by _init_worker


def _init_worker(work: _Work) -> None:
    global _WORK
    _WORK = work


def _job_inputs(work: _Work, job: Job):
    """``(metric_fn, data, labels)`` of a non-recall job: the call given to ``bootstrap_ci``."""
    sel = work.positions(job.scope)
    labels = work.labels[sel]
    if job.kind == KIND_I_AUROC:
        return (lambda d, y: i_auroc(d, y)), work.scores[job.aggregation][sel], labels
    if job.kind == KIND_FNR:
        target = job.param
        return (
            (lambda d, y: fnr_at_fpr(d, y, target).fnr),
            work.scores[job.aggregation][sel],
            labels,
        )
    pixels = (work.maps[sel], work.masks[sel], sel)
    if job.kind == KIND_AU_PRO:
        limit = job.param
        return (lambda d, _y: au_pro(d[0], d[1], limit)), pixels, labels
    if job.kind == KIND_P_AP:
        return (lambda d, _y: p_ap(d[0], d[1])), pixels, labels
    raise ValueError(f"unknown job kind {job.kind!r}")


def _recall_cis(work: _Work, scope: str) -> list:
    """Bootstrap CI (``None`` for an empty group) per (pixel FPR target, size group), in row order.

    Every group calls ``bootstrap_ci`` with the same seed, hence the same resampled rows: each
    replicate of ``recall_by_size_at_targets`` is computed once and reused for all groups.
    """
    sel = work.positions(scope)
    labels, pixels = work.labels[sel], (work.maps[sel], work.masks[sel], sel)
    cache: dict[bytes, list] = {}

    def results(d: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list:
        key = np.ascontiguousarray(d[2]).tobytes()  # the image positions of this replicate
        if key not in cache:
            cache[key] = work.recall_results(d)
        return cache[key]

    out = []
    for t, at_target in enumerate(results(pixels)):
        for g, group in enumerate(at_target.recall_by_size.groups):
            if not group.n_regions:
                out.append(None)
                continue
            fn = lambda d, _y, t=t, g=g: results(d)[t].recall_by_size.groups[g].recall  # noqa: E731
            out.append(_bootstrap(work, fn, pixels, labels))
    return out


def _bootstrap(work: _Work, fn, data, labels):
    return bootstrap_ci(
        fn,
        data,
        labels,
        n_replicates=work.n_replicates,
        confidence_level=CONFIDENCE_LEVEL,
        seed=work.seed,
    )


def _run_job(job: Job, work: _Work | None = None):
    """One job's result: a ``BootstrapCI``, or for recall a list of them (``None`` if empty)."""
    work = work if work is not None else _WORK
    if work is None:
        raise RuntimeError("worker state is not initialised")
    if job.kind == KIND_RECALL:
        return _recall_cis(work, job.scope)
    return _bootstrap(work, *_job_inputs(work, job))


def run_jobs(
    jobs: Sequence[Job], work: _Work, workers: int, on_done: Callable[[Job, object], None]
) -> dict[Job, object]:
    """Run every job, serially (``workers`` 1) or in ``workers`` processes; same results either way.

    Each job is one deterministic ``bootstrap_ci`` call with ``work.seed``, so the process that
    runs it and the completion order do not change any value. ``on_done`` is called as each job
    finishes; jobs are submitted in the order given (co-primary first).
    """
    results: dict[Job, object] = {}
    if workers <= 1:
        for job in jobs:
            results[job] = _run_job(job, work)
            on_done(job, results[job])
        return results
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(work,)) as pool:
        futures = {pool.submit(_run_job, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            results[job] = future.result()
            on_done(job, results[job])
    return results


@dataclass(frozen=True)
class PointEstimates:
    """Point estimates (``metric_fn`` on all images, as ``bootstrap_ci`` computes them) and the
    seconds one evaluation took, by job; ``recall`` holds the recall-by-size results by scope."""

    values: dict[Job, float]
    seconds: dict[Job, float]
    recall: dict[str, list]


def point_estimates(jobs: Sequence[Job], work: _Work) -> PointEstimates:
    values, seconds, recall = {}, {}, {}
    for job in jobs:
        started = time.perf_counter()
        if job.kind == KIND_RECALL:
            sel = work.positions(job.scope)
            recall[job.scope] = work.recall_results((work.maps[sel], work.masks[sel], sel))
            values[job] = float("nan")
        else:
            fn, data, labels = _job_inputs(work, job)
            values[job] = float(fn(data, labels))
        seconds[job] = time.perf_counter() - started
    return PointEstimates(values, seconds, recall)


def eta_seconds(seconds: dict[Job, float], n_replicates: int, workers: int) -> tuple[float, float]:
    """``(serial, parallel)`` estimate: each job costs one evaluation x (n_replicates + 1).

    Recall by size costs one evaluation per replicate for all its groups (cached). The parallel
    value is ``max(longest job, total / workers)``, a lower bound that ignores process start-up.
    """
    per_job = [s * (n_replicates + 1) for s in seconds.values()]
    total = sum(per_job)
    return total, max(max(per_job, default=0.0), total / max(workers, 1))


def _hms(seconds: float) -> str:
    seconds = round(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m{seconds % 60:02d}s"


def print_point_estimates(
    est: PointEstimates, n_replicates: int, workers: int, log: Callable[[str], None]
) -> None:
    log(f"point estimates (one evaluation each, before any bootstrap; {n_replicates} replicates):")
    for job, value in est.values.items():
        if job.kind == KIND_RECALL:
            for at in est.recall[job.scope]:
                for group in at.recall_by_size.groups:
                    shown = f"{group.recall:.4f}" if group.n_regions else EMPTY
                    log(
                        f"  {job.scope} recall@pixel-FPR{at.pixel_fpr_target!r} size "
                        f"[{group.low:g}, {group.high:g}) = {shown} (n_regions {group.n_regions})"
                    )
            log(f"    ({est.seconds[job]:.3f} s per evaluation)")
        else:
            log(f"  {job.label} = {value:.4f}  ({est.seconds[job]:.3f} s per evaluation)")
    serial, parallel = eta_seconds(est.seconds, n_replicates, workers)
    log(f"ETA: serial {_hms(serial)}; with {workers} worker(s) at least {_hms(parallel)}")


def _ci_text(ci) -> str:
    return f"{ci.estimate:.4f} [{ci.lower:.4f}, {ci.upper:.4f}]"


def _make_row(
    scope: str,
    labels: np.ndarray,
    metric: str,
    ci=None,
    notes: Sequence[str] = (),
    **extra,
) -> MetricRow:
    if scope != POOLED_SCOPE:
        notes = (*notes, NOTE_DESCRIPTIVE)
    values = {}
    if ci is not None:
        values = {"estimate": ci.estimate, "ci_lower": ci.lower, "ci_upper": ci.upper}
    return MetricRow(
        metric=metric,
        scope=scope,
        n_good=int(np.count_nonzero(labels == 0)),
        n_defective=int(np.count_nonzero(labels == 1)),
        note=NOTE_SEP.join(notes),
        **values,
        **extra,
    )


def _scope_rows(
    scope: str,
    aggregation: str,
    work: _Work,
    config: Config,
    results: dict[Job, object],
    recall_points: list,
) -> list[MetricRow]:
    """Rows of one scope: co-primary metrics in ``KNOWN_METRICS`` order, then the secondary ones."""
    sel = work.positions(scope)
    labels = work.labels[sel]
    rows: list[MetricRow] = []
    for name in KNOWN_METRICS:
        if name == I_AUROC:
            rows.append(
                _make_row(scope, labels, name, results[Job(scope, KIND_I_AUROC, aggregation)])
            )
        elif name in (AU_PRO_LOW, AU_PRO_HIGH):
            ci = results[Job(scope, KIND_AU_PRO, None, au_pro_limit(name))]
            rows.append(_make_row(scope, labels, name, ci))
        else:
            for target in config.fpr_targets:
                ci = results[Job(scope, KIND_FNR, aggregation, target)]
                achieved = fnr_at_fpr(work.scores[aggregation][sel], labels, target).fpr
                note = f"image-level FPR target {target!r}"
                rows.append(
                    _make_row(scope, labels, fnr_name(target), ci, [note], achieved_fpr=achieved)
                )
    rows.append(_make_row(scope, labels, P_AP, results[Job(scope, KIND_P_AP)], [NOTE_SECONDARY]))
    recall_cis = iter(results[Job(scope, KIND_RECALL)])
    for t, at_target in enumerate(recall_points):
        for group in at_target.recall_by_size.groups:
            notes = [
                recall_label(at_target.pixel_fpr_target, t == 0),
                NOTE_PIXEL_FPR,
                f"size [{group.low:g}, {group.high:g}) patches of {work.patch_size!r} px",
                NOTE_SECONDARY,
            ]
            ci = next(recall_cis)
            if ci is None:
                notes.insert(0, "no region in this group")
            name = recall_name(at_target.pixel_fpr_target, group.low, group.high)
            rows.append(_make_row(scope, labels, name, ci, notes, n_regions=group.n_regions))
    return rows


def _work(inputs: CellInputs, config: Config, seed: int, n_replicates: int) -> _Work:
    return _Work(
        classes=inputs.classes,
        labels=inputs.labels,
        scores=inputs.scores,
        maps=inputs.maps,
        masks=inputs.masks,
        pixel_fpr_targets=tuple(config.recall_by_size.pixel_fpr_targets),
        patch_size=recall_patch_size(config),
        seed=seed,
        n_replicates=n_replicates,
    )


def _scopes(inputs: CellInputs) -> list[str]:
    return [s for s in SCOPES if s == POOLED_SCOPE or np.any(inputs.classes == s)]


def cell_tables(
    inputs: CellInputs,
    config: Config,
    *,
    seed: int = BOOTSTRAP_SEED,
    n_replicates: int = DEFAULT_N_REPLICATES,
    workers: int = 1,
    log: Callable[[str], None] = lambda _line: None,
) -> dict[str, MetricTable]:
    """The metric table of every aggregation of ``inputs``, by aggregation.

    The pixel metrics are bootstrapped once and shared by the tables. ``log`` receives every point
    estimate and the ETA before the first bootstrap starts, then each CI as soon as it is done
    (co-primary metrics first).
    """
    scopes = _scopes(inputs)
    work = _work(inputs, config, seed, n_replicates)
    jobs = plan_jobs(config, scopes, inputs.aggregations)
    est = point_estimates(jobs, work)
    print_point_estimates(est, n_replicates, workers, log)

    done = [0]

    def on_done(job: Job, result: object) -> None:
        done[0] += 1
        head = f"[{done[0]}/{len(jobs)}] {job.label}"
        if job.kind == KIND_RECALL:
            log(f"{head}: {sum(r is not None for r in result)} group CIs done")
        else:
            log(f"{head} = {_ci_text(result)}")

    results = run_jobs(jobs, work, workers, on_done)
    tables = {}
    for aggregation in inputs.aggregations:
        rows: list[MetricRow] = []
        for scope in scopes:
            rows += _scope_rows(scope, aggregation, work, config, results, est.recall[scope])
        tables[aggregation] = MetricTable(
            run_id=inputs.run_id,
            resolution=inputs.resolution,
            aggregation=aggregation,
            config_hash=inputs.config_hash,
            split_hash=inputs.split_hash,
            rows=rows,
        )
    return tables


def cell_table(
    inputs: CellInputs,
    config: Config,
    *,
    aggregation: str | None = None,
    seed: int = BOOTSTRAP_SEED,
    n_replicates: int = DEFAULT_N_REPLICATES,
    workers: int = 1,
) -> MetricTable:
    """The table of one aggregation (default: the first one of ``inputs``)."""
    tables = cell_tables(inputs, config, seed=seed, n_replicates=n_replicates, workers=workers)
    return tables[aggregation or inputs.aggregations[0]]


def mlflow_params(attempt: int, seed: int, n_replicates: int) -> dict[str, object]:
    """Extra MLflow params of a metrics run (the training seed is the required param ``seed``)."""
    return {
        "bootstrap_seed": seed,
        "bootstrap_replicates": n_replicates,
        "confidence_level": CONFIDENCE_LEVEL,
        "inference_attempt": attempt,
    }


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def score(
    run_id: str,
    attempt: int,
    aggregations: str | Sequence[str],
    *,
    config_path: Path = DEFAULT_CONFIG,
    split_path: Path = DEFAULT_SPLIT,
    data_root: Path = DEFAULT_DATA,
    runs_root: Path = Path(LOCAL_ROOT),
    out: Path = DEFAULT_OUT,
    tracking_path: Path = DEFAULT_MLFLOW,
    seed: int = BOOTSTRAP_SEED,
    n_replicates: int = DEFAULT_N_REPLICATES,
    workers: int = 1,
    eta_only: bool = False,
    log: Callable[[str], None] = lambda _line: None,
) -> list[tuple[MetricTable, str]]:
    """Compute, write and log the cells of ``aggregations``; return ``(table, MLflow run id)`` each.

    Every check that can fail (inputs, existing output files, the MLflow store) runs before the
    bootstrap. Each table is written inside its own MLflow run, so a failed write ends that run
    FAILED. ``eta_only`` prints the point estimates and the ETA, then stops: nothing is written.
    """
    from project1.ops.tracking import open_store, track_run  # mlflow is imported only when needed

    config = load_config(config_path)
    inputs = load_inputs(
        run_id,
        attempt,
        aggregations,
        config=config,
        split_path=split_path,
        data_root=data_root,
        runs_root=runs_root,
    )
    if eta_only:
        jobs = plan_jobs(config, _scopes(inputs), inputs.aggregations)
        work = _work(inputs, config, seed, n_replicates)
        print_point_estimates(point_estimates(jobs, work), n_replicates, workers, log)
        return []
    for aggregation in inputs.aggregations:
        for path in metric_table_paths(out, run_id, aggregation):
            if path.exists():
                raise ContractError(
                    f"{path}: file already exists; a contract file is never overwritten"
                )
    open_store(tracking_path)  # fail now, not after the bootstrap
    tables = cell_tables(
        inputs, config, seed=seed, n_replicates=n_replicates, workers=workers, log=log
    )
    commit, dirty = git_state(REPO_ROOT)
    logged = []
    for aggregation, table in tables.items():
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
        logged.append((table, run.mlflow_run_id))
    return logged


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
    sc = sub.add_parser("score", help="metrics with bootstrap CIs of one run-id and aggregation(s)")
    sc.add_argument("--run-id", required=True)
    sc.add_argument("--attempt", required=True, type=int)
    sc.add_argument(
        "--aggregation",
        required=True,
        action="append",
        help="config aggregation; repeat it to score several cells sharing the pixel metrics",
    )
    sc.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="processes for the bootstrap jobs (1 = serial; results are identical)",
    )
    sc.add_argument(
        "--eta-only",
        action="store_true",
        help="print the point estimates, the seconds per evaluation and the ETA; write nothing",
    )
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
        logged = score(
            args.run_id,
            args.attempt,
            args.aggregation,
            config_path=args.config,
            split_path=args.split,
            data_root=args.data,
            runs_root=args.runs_root,
            out=args.out,
            tracking_path=args.mlflow,
            workers=args.workers,
            eta_only=args.eta_only,
            log=lambda line: print(line, flush=True),
        )
        for table, mlflow_run_id in logged:
            paths = metric_table_paths(args.out, table.run_id, table.aggregation)
            print("wrote " + " and ".join(p.as_posix() for p in paths))
            print(
                f"MLflow run {mlflow_run_id} (run_kind {RUN_KIND}, aggregation {table.aggregation})"
            )
        return 0
    result = report(args.tables_dir, args.out_md, config_path=args.config, split_path=args.split)
    print(f"wrote {args.out_md.as_posix()}")
    if result is not None:
        print(gate_lines(result)[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
