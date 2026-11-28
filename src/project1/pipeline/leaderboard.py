"""Leaderboard of the dev results: ``reports/leaderboard.{md,json}``.

One table for the whole project, one row per model step, in the order the steps were run:

    R0-392 -> R0-644 -> K1 (ViT-B) -> K2 A0 (K1 + new map post-processing) -> K2 A2m (native tiles)

Reported metrics (owner decision 2026-11-28): **I-AUROC** (image level, per aggregation),
**AU-PRO@0.30** (pixel level) and **recall of the ground-truth regions under one 392 px patch at a
pixel-level FPR of 5%** (the small-defect question of the project). AU-PRO@0.05 and FNR@FPR are
still computed by the metric code and stay in the raw metric tables, the K2 CSV and MLflow; they
are not shown here.

A second table gives the paired differences of each step against the step before it (same dev
images, same bootstrap resamples): "interval excludes 0" / "includes 0". **Nothing is ranked.**

Inputs (all committed, CPU only):

* round 0 and K1: metric tables ``reports/score_cell/<run-id>/<aggregation>.{json,csv}``
  (contract readers), inference records ``reports/infer_dev/results/<run-id>.launch-<k>.json``,
  training records, paired comparisons ``reports/compare/*.json``;
* K2: ``reports/k2b/phase_c_metrics.csv`` (written by ``project1.kaizen2.phase_c``), its group-map
  inference records ``reports/k2b/results/<run-id>.groups-launch-<k>.json`` and the A2m training
  record.

Every shown number is traced to its source file and field (:func:`trace_lines`). Output is UTF-8,
LF, no absolute path, no time stamp, byte-identical across runs.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from project1.core.config import Config, config_hash, load_config
from project1.core.contracts import InferenceMetadata, TrainMetadata
from project1.core.contracts.provenance import ContractError, check_hashes, validate_model
from project1.core.data import load_split

NOT_RUN_RESOLUTIONS = (1022,)  # plan section 14, 2026-11-27: not run (cost and time)
STAGES = {"baseline": "R0-392", "r0s": "R0-644", "k1b": "K1"}
I_AUROC = "I-AUROC"
AUPRO = "AU-PRO@0.30"
RECALL_TABLE = "recall@pixel-FPR0.05/size0-1"  # name in the score-cell metric tables
RECALL_K2 = "recall[size:<1]@pixelFPR0.05"  # same quantity, name in the K2 CSV
REPORTED = (AUPRO, "recall<1 patch @ pixel-FPR 5%")

# K2 (kaizen round 2, "k2b" in file names). Rows of reports/k2b/phase_c_metrics.csv.
K2_A0, K2_ARM, K2_REF = "A0", "A2m", "K1 default"
K2_A0_RUN = "k1b644-20261126T141828Z-h100-base"  # A0 reuses the K1 checkpoint
K2_ARM_RUN = "k2ba2m518-20261127T190623Z-l40s-base"  # seed 9, the arm kept by the K2 rule
MAPS_DEFAULT = "upstream: all layers, blur"
MAPS_S1 = "S1 shallow layers, no blur"

DEFAULT_TABLES = Path("reports/score_cell")
DEFAULT_INFER = Path("reports/infer_dev/results")
DEFAULT_TRAIN_DIRS = (Path("reports/baseline_392/results"), Path("reports/experiments"))
DEFAULT_COMPARE = Path("reports/compare")
DEFAULT_K2_CSV = Path("reports/k2b/phase_c_metrics.csv")
DEFAULT_K2_RECORDS = Path("reports/k2b/results")
DEFAULT_OUT = Path("reports")


@dataclass
class Traced:
    """A displayed cell and the raw values it was made from: ``(file, field, value)`` each."""

    text: str
    sources: list[tuple[str, str, object]] = field(default_factory=list)


def _posix(path: Path) -> str:
    return Path(path).as_posix()


def _ci_text(est: float, lo: float, hi: float) -> str:
    return f"{est:.4f} [{lo:.4f}, {hi:.4f}]"


def _table_cell(path: str, table, metric: str) -> Traced | None:
    """``estimate [CI]`` of a pooled metric-table row, ``None`` when the table has no such row."""
    try:
        row = table.row(metric)
    except ContractError:
        return None
    base = f"rows[{metric}/pooled]"
    return Traced(
        _ci_text(row.estimate, row.ci_lower, row.ci_upper),
        [
            (path, f"{base}.estimate", row.estimate),
            (path, f"{base}.ci_lower", row.ci_lower),
            (path, f"{base}.ci_upper", row.ci_upper),
        ],
    )


def stage_of(run_id: str) -> str:
    return STAGES.get(run_id.split("-", 1)[0].rstrip("0123456789"), "other")


def read_infer_record(infer_dir: Path, run_id: str, chash: str, shash: str):
    """``(path, InferenceMetadata, TrainMetadata)``: first ok launch with attempt 1."""
    for path in sorted(Path(infer_dir).glob(f"{run_id}.launch-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record.get("ok") or record.get("attempt") != 1:
            continue
        inf = validate_model(path, InferenceMetadata, record["read_back"]["inference_metadata"])
        trn = validate_model(path, TrainMetadata, record["train_metadata"])
        for m in (inf, trn):
            check_hashes(path, m, config_hash=chash, split_hash=shash)
            if m.run_id != run_id:
                raise ContractError(f"{path}: run_id {m.run_id} differs from {run_id}")
        return _posix(path), inf, trn
    raise ContractError(f"{infer_dir}: no ok inference record with attempt 1 for {run_id}")


def read_train_record(train_dirs: Sequence[Path], run_id: str) -> tuple[str, dict]:
    """The training job record (``job == "train"``) of ``run_id``."""
    for root in train_dirs:
        for path in sorted(Path(root).glob(f"**/{run_id}.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("job") == "train" and record.get("run_id") == run_id:
                return _posix(path), record
    raise ContractError(f"no training record for {run_id} under {[str(p) for p in train_dirs]}")


def _latency(path: str, value: float, gpu: str, field_name: str) -> Traced:
    return Traced(f"{value * 1000:.1f} ({gpu})", [(path, field_name, value)])


def _cost(path: str, value: float) -> Traced:
    return Traced(f"{value:.2f}", [(path, "cost_usd_upper", value)])


def round0_k1_rows(config: Config, split_hash: str, tables_dir, infer_dir, train_dirs):
    """Rows of the runs scored by ``pipeline.score_cell`` (round 0 and K1)."""
    from project1.pipeline.score_cell import read_tables

    chash = config_hash(config)
    tables = read_tables(Path(tables_dir), config, split_hash)
    rows, counts = [], set()
    for run_id in sorted(tables, key=lambda r: (stage_of(r) == "K1", tables[r][0].resolution, r)):
        ipath, inf, trn = read_infer_record(infer_dir, run_id, chash, split_hash)
        tpath, trec = read_train_record(train_dirs, run_id)
        by_agg = {t.aggregation: t for t in tables[run_id]}
        first = by_agg[config.aggregations[0]]  # pixel metrics do not depend on the aggregation
        fpath = _posix(Path(tables_dir) / run_id / f"{first.aggregation}.json")
        counts.add((first.row(I_AUROC).n_good, first.row(I_AUROC).n_defective))
        rows.append(
            {
                "stage": stage_of(run_id),
                "run_id": run_id,
                "resolution": first.resolution,
                "backbone": trn.backbone,
                "maps": MAPS_DEFAULT,
                "i_auroc": {
                    agg: _table_cell(
                        _posix(Path(tables_dir) / run_id / f"{agg}.json"), by_agg[agg], I_AUROC
                    )
                    for agg in config.aggregations
                },
                REPORTED[0]: _table_cell(fpath, first, AUPRO),
                REPORTED[1]: _table_cell(fpath, first, RECALL_TABLE),
                "latency_ms": _latency(
                    ipath,
                    inf.latency_median_seconds,
                    inf.gpu_type,
                    "read_back.inference_metadata.latency_median_seconds",
                ),
                "train_cost_upper_usd": _cost(tpath, trec["cost_usd_upper"]),
            }
        )
    return rows, counts


def read_k2_csv(path: Path) -> dict[tuple[str, str, str], tuple[int, dict]]:
    """``(row, metric, aggregation) -> (line index, csv row)`` for the pooled scope."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        out = {}
        for i, r in enumerate(csv.DictReader(f)):
            if r["scope"] == "pooled":
                out[(r["row"], r["metric"], r["aggregation"])] = (i, r)
    return out


def _k2_cell(cells: dict, path: str, row: str, metric: str, agg: str, sign: int = 1) -> Traced:
    """``estimate [CI]`` from the K2 CSV; ``sign=-1`` turns ``X - Y`` into ``Y - X``.

    Flipping a paired percentile CI: ``[lo, hi]`` of ``X - Y`` is ``[-hi, -lo]`` of ``Y - X``.
    """
    i, r = cells[(row, metric, agg)]
    raw = {k: float(r[k]) for k in ("estimate", "ci_lower", "ci_upper")}
    base = f"line {i + 2}"
    if sign > 0:
        shown = [("estimate", raw["estimate"]), ("ci_lower", raw["ci_lower"]),
                 ("ci_upper", raw["ci_upper"])]  # fmt: skip
    else:
        shown = [("-estimate", -raw["estimate"]), ("-ci_upper", -raw["ci_upper"]),
                 ("-ci_lower", -raw["ci_lower"])]  # fmt: skip
    return Traced(_ci_text(*(v for _, v in shown)), [(path, f"{base}.{k}", v) for k, v in shown])


def _groups_record(records_dir: Path, run_id: str, crop: int | None) -> tuple[str, dict]:
    """The first ok group-map inference record of ``run_id`` with that ``crop`` flag."""
    for path in sorted(Path(records_dir).glob(f"{run_id}.groups-launch-*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("ok") and (rec.get("k2b_flags") or {}).get("crop") == crop:
            return _posix(path), rec
    raise ContractError(f"{records_dir}: no ok group-map record of {run_id} with crop={crop}")


def k2_rows(config: Config, k2_csv: Path, records_dir: Path, train_dirs, k1_row: dict | None):
    """The two K2 rows (A0, A2m) from the K2 CSV and their records."""
    cells = read_k2_csv(k2_csv)
    path = _posix(k2_csv)
    rows = []
    for name, run_id, crop in ((K2_A0, K2_A0_RUN, None), (K2_ARM, K2_ARM_RUN, 518)):
        rpath, rec = _groups_record(records_dir, run_id, crop)
        im = rec["read_back"]["inference_metadata"]
        if name == K2_A0:
            cost = Traced("0 (K1 ckpt)", [])
            backbone = k1_row["backbone"] if k1_row else rec["backbone"]
            res = 644
        else:
            tpath, trec = read_train_record(train_dirs, run_id)
            cost = _cost(tpath, trec["cost_usd_upper"])
            backbone, res = rec["backbone"], "518 x 9 tiles"
        rows.append(
            {
                "stage": f"K2 {name}",
                "run_id": run_id,
                "resolution": res,
                "backbone": backbone,
                "maps": MAPS_S1,
                "i_auroc": {
                    agg: _k2_cell(cells, path, name, I_AUROC, agg) for agg in config.aggregations
                },
                REPORTED[0]: _k2_cell(cells, path, name, AUPRO, "pixel"),
                REPORTED[1]: _k2_cell(cells, path, name, RECALL_K2, "pixel"),
                "latency_ms": _latency(
                    rpath,
                    im["latency_median_seconds"],
                    im["gpu_type"],
                    "read_back.inference_metadata.latency_median_seconds",
                ),
                "train_cost_upper_usd": cost,
            }
        )
    paired = []
    for metric, agg, label in [
        *((I_AUROC, a, I_AUROC) for a in config.aggregations),
        (AUPRO, "pixel", AUPRO),
        (RECALL_K2, "pixel", REPORTED[1]),
    ]:
        shown_agg = None if agg == "pixel" else agg
        for a, b, row, sign in (
            ("K2 A0", "K1", f"{K2_REF} - {K2_A0}", -1),
            ("K2 A2m", "K2 A0", f"{K2_ARM} - {K2_A0}", 1),
        ):
            cell = _k2_cell(cells, path, row, metric, agg, sign)
            paired.append(_paired(a, b, label, shown_agg, cell))
    return rows, paired


def _paired(a: str, b: str, metric: str, agg: str | None, diff: Traced) -> dict:
    lo, hi = (float(x) for x in diff.text.split("[")[1].rstrip("]").split(","))
    return {
        "a": a,
        "b": b,
        "metric": metric,
        "aggregation": agg,
        "diff": diff,
        "interval": "excludes 0" if lo > 0 or hi < 0 else "includes 0",
    }


def compare_rows(compare_dir: Path, chash: str, shash: str) -> list[dict]:
    """Paired differences of ``reports/compare/*.json`` for the reported metrics only."""
    out = []
    for path in sorted(Path(compare_dir).glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("config_hash") != chash or doc.get("split_hash") != shash:
            raise ContractError(f"{path}: config_hash or split_hash differs")
        for i, r in enumerate(doc["rows"]):
            if r["metric"] not in (I_AUROC, AUPRO):
                continue
            d = r["diff"]
            diff = Traced(
                _ci_text(d["estimate"], d["lower"], d["upper"]),
                [
                    (_posix(path), f"rows[{i}].diff.estimate", d["estimate"]),
                    (_posix(path), f"rows[{i}].diff.lower", d["lower"]),
                    (_posix(path), f"rows[{i}].diff.upper", d["upper"]),
                ],
            )
            a, b = stage_of(doc["run_a"]), stage_of(doc["run_b"])
            out.append(_paired(a, b, r["metric"], r["aggregation"], diff))
    return out


def build(
    config: Config,
    split_hash: str,
    *,
    tables_dir: Path = DEFAULT_TABLES,
    infer_dir: Path = DEFAULT_INFER,
    train_dirs: Sequence[Path] = DEFAULT_TRAIN_DIRS,
    compare_dir: Path = DEFAULT_COMPARE,
    k2_csv: Path | None = DEFAULT_K2_CSV,
    k2_records: Path = DEFAULT_K2_RECORDS,
) -> dict:
    """The leaderboard document: rows, paired differences and the trace of every number."""
    chash = config_hash(config)
    for res in NOT_RUN_RESOLUTIONS:
        if res not in config.resolutions:
            raise ContractError(f"{res} is not a frozen resolution")
    rows, counts = round0_k1_rows(config, split_hash, tables_dir, infer_dir, train_dirs)
    paired = compare_rows(compare_dir, chash, split_hash)
    if k2_csv is not None and Path(k2_csv).exists():
        k1 = next((r for r in rows if r["stage"] == "K1"), None)
        more, more_paired = k2_rows(config, Path(k2_csv), Path(k2_records), train_dirs, k1)
        rows += more
        paired += more_paired
    order = [r["stage"] for r in rows]
    paired.sort(key=lambda p: (order.index(p["a"]) if p["a"] in order else 99, p["metric"]))
    return {
        "config_hash": chash,
        "split_hash": split_hash,
        "aggregations": list(config.aggregations),
        "reported": [I_AUROC, *REPORTED],
        "not_run_resolutions": list(NOT_RUN_RESOLUTIONS),
        "n_good_defective": sorted(counts),
        "rows": rows,
        "paired": paired,
    }


def _plain(value):
    """JSON form: a :class:`Traced` becomes ``{"text", "sources": [{file, field, value}]}``."""
    if isinstance(value, Traced):
        return {
            "text": value.text,
            "sources": [{"file": f, "field": k, "value": v} for f, k, v in value.sources],
        }
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def render_json(doc: dict) -> str:
    return json.dumps(_plain(doc), indent=2, sort_keys=True) + "\n"


def _t(cell: Traced | None) -> str:
    return cell.text if cell is not None else "-"


def render_md(doc: dict) -> str:
    aggs = doc["aggregations"]
    counts = ", ".join(f"{g} good / {d} defective" for g, d in doc["n_good_defective"])
    not_run = ", ".join(f"{r} px" for r in doc["not_run_resolutions"])
    lines = [
        "# Leaderboard (dev only)",
        "",
        "<!-- Generated by `uv run p1 leaderboard`; do not edit by hand. -->",
        "",
        f"Every number is [M], on the **dev split only** ({counts}, pooled over the three "
        "classes), training seed 9. Cells are `estimate [95% CI]` (stratified percentile "
        "bootstrap). Rows are the model steps in the order they were run; **they are not "
        "ranked**. K2 was chosen on the same dev images (post-hoc), so its rows are optimistic. "
        f"Round 0 at {not_run} was not run (cost and time, plan section 14, 2026-11-27). "
        "Latency: median per image, batch 1, warm, on the inference GPU. Train USD: the "
        "wall-clock upper bound of the training record. Config `"
        + doc["config_hash"][:12]
        + "...`, split `"
        + doc["split_hash"][:12]
        + "...`.",
        "",
        "## Main table",
        "",
        f"| step | run | input px | backbone | anomaly map | I-AUROC ({aggs[0]}) | "
        + " | ".join(REPORTED)
        + " | latency ms | train USD |",
        "|---|---|---|---|---|---|" + "---|" * len(REPORTED) + "---|---|",
    ]
    for r in doc["rows"]:
        lines.append(
            f"| {r['stage']} | `{r['run_id']}` | {r['resolution']} | {r['backbone']} | "
            f"{r['maps']} | {_t(r['i_auroc'][aggs[0]])} | "
            + " | ".join(_t(r[m]) for m in REPORTED)
            + f" | {r['latency_ms'].text} | {r['train_cost_upper_usd'].text} |"
        )
    lines += [
        "",
        "## I-AUROC by image-score aggregation",
        "",
        "| step | " + " | ".join(aggs) + " |",
        "|---|" + "---|" * len(aggs),
    ]
    for r in doc["rows"]:
        lines.append(f"| {r['stage']} | " + " | ".join(_t(r["i_auroc"][a]) for a in aggs) + " |")
    lines += [
        "",
        "## Paired differences, each step minus the step before (same dev images)",
        "",
        "An interval that excludes 0 is evidence of a difference on dev for that metric only; no "
        "multiple-comparison correction. Round 0 and K1: `reports/compare/*.json`. K2: "
        "`reports/k2b/phase_c_metrics.csv` (K2 A0 - K1 is its row `K1 default - A0` with the "
        "sign flipped).",
        "",
        "| A | B | metric | aggregation | A - B [95% CI] | interval |",
        "|---|---|---|---|---|---|",
    ]
    for p in doc["paired"]:
        lines.append(
            f"| {p['a']} | {p['b']} | {p['metric']} | {p['aggregation'] or '-'} | "
            f"{p['diff'].text} | {p['interval']} |"
        )
    return "\n".join(lines) + "\n"


def trace_lines(doc: dict) -> list[str]:
    """``shown text <- file:field = raw value`` for every number of the leaderboard."""
    out: list[str] = []

    def walk(value) -> None:
        if isinstance(value, Traced):
            for f, k, v in value.sources:
                out.append(f"{value.text:<28} <- {f}:{k} = {v!r}")
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(doc["rows"])
    walk(doc["paired"])
    return out


def write(
    out_dir: Path = DEFAULT_OUT,
    *,
    config_path: Path = Path("configs/round0.yaml"),
    split_path: Path = Path("split.json"),
    **inputs,
) -> tuple[dict, Path, Path]:
    """Build and write ``leaderboard.md`` and ``leaderboard.json`` under ``out_dir``."""
    config = load_config(config_path)
    doc = build(config, load_split(split_path)["sha256"], **inputs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / "leaderboard.md", out_dir / "leaderboard.json"
    md.write_bytes(render_md(doc).encode("utf-8"))
    js.write_bytes(render_json(doc).encode("utf-8"))
    return doc, md, js
