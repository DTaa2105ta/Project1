"""Leaderboard of the dev results: ``reports/leaderboard.{md,json}`` (Refs #24).

One row per run x aggregation with the four co-primary metrics side by side (``estimate [95% CI]``),
inference latency and peak VRAM, and training cost; the 1022 px cells of round 0 are listed as
not run (owner decision 2026-11-27, plan section 14). A second table lists the paired differences
of ``reports/compare`` with "interval excludes 0" / "interval includes 0".

Rows are ordered by resolution, then by run-id, then by the config's aggregation order. **Nothing
is ranked or selected here**: the selection rule of plan 7.6 is not applied in round 0 (plan
section 14, 2026-11-27).

Inputs, read through the contract readers where a contract exists:

* metric tables ``reports/score_cell/<run-id>/<aggregation>.{json,csv}``
  (:func:`project1.pipeline.score_cell.read_tables`: ``read_metric_table`` and
  ``read_metric_table_csv``, JSON == CSV, both hashes checked);
* inference records ``reports/infer_dev/results/<run-id>.launch-<k>.json``: their
  ``read_back.inference_metadata`` and ``train_metadata`` blocks are validated against the
  ``InferenceMetadata`` / ``TrainMetadata`` contracts and their hashes;
* training records ``reports/baseline_392/results/<run-id>.json`` and
  ``reports/experiments/*/results/<run-id>.json`` (job results, no contract: plain JSON);
* paired comparisons ``reports/compare/*.json`` (written by ``project1.pipeline.compare``, no
  contract: plain JSON).

Every number of the output is traced to its source file and field (:func:`trace_lines`). Output is
UTF-8 with LF line endings, has no absolute path and no time stamp, and is byte-identical across
runs.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from project1.core.config import Config, config_hash, load_config
from project1.core.contracts import InferenceMetadata, TrainMetadata
from project1.core.contracts.provenance import ContractError, check_hashes, validate_model
from project1.core.data import load_split

NOT_RUN = "not run (owner decision 2026-11-27)"
NOT_RUN_RESOLUTIONS = (1022,)  # plan section 14, 2026-11-27 (row a)
# Role of a run, by run-id prefix (plan section 14: round 0 = #20 and R0-644; K1 = kaizen 1).
ROUND0 = "round 0"
ROLES = {"baseline": ROUND0, "r0s": ROUND0, "k1b": "kaizen 1 (K1)"}
DEFAULT_TABLES = Path("reports/score_cell")
DEFAULT_INFER = Path("reports/infer_dev/results")
DEFAULT_TRAIN_DIRS = (Path("reports/baseline_392/results"), Path("reports/experiments"))
DEFAULT_COMPARE = Path("reports/compare")
DEFAULT_OUT = Path("reports")
FNR_PREFIX = "FNR@FPR"


@dataclass
class Traced:
    """A displayed cell and the raw values it was made from: ``(file, field, value)`` each."""

    text: str
    sources: list[tuple[str, str, object]] = field(default_factory=list)


def co_primary_metrics(config: Config) -> list[str]:
    """Metric names of the tables for ``selection.metrics`` (``FNR@FPR`` -> one per FPR target)."""
    out: list[str] = []
    for name in config.selection.metrics:
        if name == FNR_PREFIX:
            out += [f"{FNR_PREFIX}@{t!r}" for t in config.fpr_targets]
        else:
            out.append(name)
    return out


def _posix(path: Path) -> str:
    return Path(path).as_posix()


def _ci(path: str, row, metric: str) -> Traced:
    base = f"rows[{metric}/pooled]"
    return Traced(
        f"{row.estimate:.4f} [{row.ci_lower:.4f}, {row.ci_upper:.4f}]",
        [
            (path, f"{base}.estimate", row.estimate),
            (path, f"{base}.ci_lower", row.ci_lower),
            (path, f"{base}.ci_upper", row.ci_upper),
        ],
    )


def role_of(run_id: str) -> str:
    return ROLES.get(run_id.split("-", 1)[0].rstrip("0123456789"), "other")


def read_infer_record(infer_dir: Path, run_id: str, chash: str, shash: str):
    """``(path, record, InferenceMetadata, TrainMetadata)``: first ok launch with attempt 1."""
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
        return _posix(path), record, inf, trn
    raise ContractError(f"{infer_dir}: no ok inference record with attempt 1 for {run_id}")


def read_train_record(train_dirs: Sequence[Path], run_id: str) -> tuple[str, dict]:
    """The training job record (``job == "train"``) of ``run_id``."""
    for root in train_dirs:
        for path in sorted(Path(root).glob(f"**/{run_id}.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("job") == "train" and record.get("run_id") == run_id:
                return _posix(path), record
    raise ContractError(f"no training record for {run_id} under {[str(p) for p in train_dirs]}")


def build(
    config: Config,
    split_hash: str,
    *,
    tables_dir: Path = DEFAULT_TABLES,
    infer_dir: Path = DEFAULT_INFER,
    train_dirs: Sequence[Path] = DEFAULT_TRAIN_DIRS,
    compare_dir: Path = DEFAULT_COMPARE,
) -> dict:
    """The leaderboard document: rows, paired differences and the trace of every number."""
    from project1.pipeline.score_cell import read_tables

    chash = config_hash(config)
    metrics = co_primary_metrics(config)
    tables = read_tables(Path(tables_dir), config, split_hash)
    # round-0 runs first, then the others (kaizen); by resolution and run-id. Not a ranking.
    runs = sorted(tables, key=lambda r: (role_of(r) != ROUND0, tables[r][0].resolution, r))
    rows: list[dict] = []
    n_counts: set[tuple[int, int]] = set()
    for run_id in runs:
        ipath, irec, inf, trn = read_infer_record(infer_dir, run_id, chash, split_hash)
        tpath, trec = read_train_record(train_dirs, run_id)
        common = {
            "latency_ms": Traced(
                f"{inf.latency_median_seconds * 1000:.1f}",
                [
                    (
                        ipath,
                        "read_back.inference_metadata.latency_median_seconds",
                        inf.latency_median_seconds,
                    )
                ],
            ),
            "peak_vram_gib": Traced(
                f"{inf.peak_vram_gib:.3f}",
                [(ipath, "read_back.inference_metadata.peak_vram_gib", inf.peak_vram_gib)],
            ),
            "train_cost_usd": Traced(
                f"{trn.cost_usd:.2f}", [(ipath, "train_metadata.cost_usd", trn.cost_usd)]
            ),
            "train_cost_upper_usd": Traced(
                f"{trec['cost_usd_upper']:.2f}",
                [(tpath, "cost_usd_upper", trec["cost_usd_upper"])],
            ),
        }
        for table in tables[run_id]:
            json_path = _posix(Path(tables_dir) / run_id / f"{table.aggregation}.json")
            cells = {}
            for metric in metrics:
                row = table.row(metric)
                n_counts.add((row.n_good, row.n_defective))
                cells[metric] = _ci(json_path, row, metric)
            rows.append(
                {
                    "role": role_of(run_id),
                    "run_id": run_id,
                    "resolution": table.resolution,
                    "backbone": trn.backbone,
                    "train_gpu": trn.gpu_type,
                    "infer_gpu": inf.gpu_type,
                    "aggregation": table.aggregation,
                    "metrics": cells,
                    **common,
                }
            )
    at = sum(1 for r in rows if r["role"] == ROUND0)  # after the round-0 rows, before kaizen
    for resolution in NOT_RUN_RESOLUTIONS:
        if resolution not in config.resolutions:
            raise ContractError(f"{resolution} is not a frozen resolution")
        for aggregation in config.aggregations:
            row = {
                "role": ROUND0,
                "run_id": None,
                "resolution": resolution,
                "aggregation": aggregation,
                "status": NOT_RUN,
            }
            rows.insert(at, row)
            at += 1
    paired = []
    for path in sorted(Path(compare_dir).glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("config_hash") != chash or doc.get("split_hash") != split_hash:
            raise ContractError(f"{path}: config_hash or split_hash differs")
        for i, r in enumerate(doc["rows"]):
            d = r["diff"]
            excludes = d["lower"] > 0 or d["upper"] < 0
            paired.append(
                {
                    "run_a": doc["run_a"],
                    "run_b": doc["run_b"],
                    "metric": r["metric"],
                    "aggregation": r["aggregation"],
                    "diff": Traced(
                        f"{d['estimate']:.4f} [{d['lower']:.4f}, {d['upper']:.4f}]",
                        [
                            (_posix(path), f"rows[{i}].diff.estimate", d["estimate"]),
                            (_posix(path), f"rows[{i}].diff.lower", d["lower"]),
                            (_posix(path), f"rows[{i}].diff.upper", d["upper"]),
                        ],
                    ),
                    "interval": "excludes 0" if excludes else "includes 0",
                }
            )
    return {
        "config_hash": chash,
        "split_hash": split_hash,
        "metrics": metrics,
        "n_good_defective": sorted(n_counts),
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


def render_md(doc: dict) -> str:
    metrics = doc["metrics"]
    counts = ", ".join(f"{g} good / {d} defective" for g, d in doc["n_good_defective"])
    lines = [
        "# Leaderboard (dev only)",
        "",
        "<!-- Generated by `uv run p1 leaderboard`; do not edit by hand. -->",
        "",
        f"Every number is [M], on the **dev split only** ({counts}, pooled over the three "
        "classes), one training seed (9) per run. Metric cells are `estimate [95% CI]` (percentile "
        "bootstrap, see `reports/score_cell/report.md`); FNR is at an image-level FPR target of "
        "5% (lower FNR is fewer missed defective images). Latency is the median per image, "
        "batch 1, warm, post-processing included, on the inference GPU; peak VRAM is that of the "
        "inference. Train cost: `cost_usd` of the training metadata (in container) and "
        "`cost_usd_upper` of the training record (wall clock, the budget bound), in USD.",
        "",
        "Round-0 rows come first (by resolution, then the config's aggregation order), then the "
        "kaizen run. **They are not "
        "ranked**: the selection rule of plan 7.6 is not applied in round 0 because the 1022 px "
        "cells were not run (plan section 14, 2026-11-27). K1 is a kaizen round; it does not "
        "replace a round-0 cell. Config `"
        + doc["config_hash"][:12]
        + "...`, split `"
        + doc["split_hash"][:12]
        + "...`.",
        "",
        "| role | run | res | backbone | train GPU | aggregation | "
        + " | ".join(metrics)
        + " | latency ms (GPU) | peak VRAM GiB | train USD | train USD upper |",
        "|---|---|---|---|---|---|" + "---|" * len(metrics) + "---|---|---|---|",
    ]
    for r in doc["rows"]:
        if r.get("status"):
            lines.append(
                f"| {r['role']} | {r['status']} | {r['resolution']} | - | - | {r['aggregation']} | "
                + " | ".join("not run" for _ in metrics)
                + " | - | - | - | - |"
            )
            continue
        lines.append(
            f"| {r['role']} | `{r['run_id']}` | {r['resolution']} | {r['backbone']} | "
            f"{r['train_gpu']} | {r['aggregation']} | "
            + " | ".join(r["metrics"][m].text for m in metrics)
            + f" | {r['latency_ms'].text} ({r['infer_gpu']}) | {r['peak_vram_gib'].text} | "
            f"{r['train_cost_usd'].text} | {r['train_cost_upper_usd'].text} |"
        )
    lines += [
        "",
        "## Paired differences (A - B, same dev images)",
        "",
        "From `reports/compare/*.json` (`python -m project1.compare`). An interval that excludes 0 "
        "is evidence of a difference on dev for that metric only; no multiple-comparison "
        "correction is applied; whether a difference counts for a kaizen round is decided by "
        "that round's registration in plan section 14. AU-PRO does not depend on the "
        "aggregation (`-`).",
        "",
        "| A | B | metric | aggregation | A - B [95% CI] | interval |",
        "|---|---|---|---|---|---|",
    ]
    for p in doc["paired"]:
        lines.append(
            f"| `{p['run_a']}` | `{p['run_b']}` | {p['metric']} | {p['aggregation'] or '-'} | "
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
