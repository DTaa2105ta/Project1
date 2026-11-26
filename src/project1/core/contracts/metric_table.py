"""The metric table of one cell of the round-0 table (task #22): one run-id, one aggregation.

Written by ``project1.score_cell`` (#22), read by its report and by #24 (the 9 combinations). Two
files with the same content, ``<out>/<run-id>/<aggregation>.json`` and ``.csv``
(:func:`metric_table_paths`). The JSON carries the provenance block **with** ``aggregation`` as
top-level keys and ``rows``; the CSV has one line per row with the columns ``ROW_COLUMNS``
followed by the provenance columns ``PROVENANCE_FIELDS`` (repeated on every line).

A row: ``metric``, ``scope`` (``POOLED_SCOPE`` or a class name), ``estimate``, ``ci_lower``,
``ci_upper`` (the 95% bootstrap interval; the three are all empty, ``None``, when the metric is
undefined on the images of the row, e.g. a size group without a region), ``achieved_fpr`` (only
FNR@FPR rows), ``n_good``, ``n_defective`` (the images behind the row), ``n_regions`` (only
recall-by-size rows) and ``note`` (free text). ``(metric, scope)`` is unique. An empty field is
absent from a JSON row and an empty cell in the CSV. Floats are written with ``repr`` in both files,
so they round-trip exactly. Rows keep the writer's order. A writer never overwrites a file.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from pydantic import Field, model_validator

from project1.core.contracts.provenance import (
    PROVENANCE_FIELDS,
    ContractError,
    ContractModel,
    Finite,
    Provenance,
    check_hashes,
    dump_model,
    load_model,
    validate_model,
    write_json,
)
from project1.core.split import CLASSES

POOLED_SCOPE = "pooled"  # copy of tracking.POOLED_SCOPE (this package must not import mlflow)
SCOPES = (POOLED_SCOPE, *CLASSES)
JSON_SUFFIX = ".json"
CSV_SUFFIX = ".csv"
ROW_COLUMNS = (
    "metric",
    "scope",
    "estimate",
    "ci_lower",
    "ci_upper",
    "achieved_fpr",
    "n_good",
    "n_defective",
    "n_regions",
    "note",
)
CSV_COLUMNS = ROW_COLUMNS + PROVENANCE_FIELDS
_INT_COLUMNS = ("n_good", "n_defective", "n_regions", "resolution", "schema_version")
_FLOAT_COLUMNS = ("estimate", "ci_lower", "ci_upper", "achieved_fpr")


class MetricRow(ContractModel):
    metric: str = Field(min_length=1)
    scope: str
    estimate: Finite | None = None
    ci_lower: Finite | None = None
    ci_upper: Finite | None = None
    achieved_fpr: Finite | None = None
    n_good: int = Field(ge=0)
    n_defective: int = Field(ge=0)
    n_regions: int | None = Field(default=None, ge=0)
    note: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> MetricRow:
        if self.scope not in SCOPES:
            raise ValueError(f"field 'scope': {self.scope!r} is not one of {list(SCOPES)}")
        values = (self.estimate, self.ci_lower, self.ci_upper)
        if any(v is None for v in values) and any(v is not None for v in values):
            raise ValueError(
                f"row {self.metric!r}/{self.scope!r}: estimate, ci_lower and ci_upper are all "
                "present or all empty"
            )
        if self.ci_lower is not None and self.ci_lower > self.ci_upper:
            raise ValueError(
                f"row {self.metric!r}/{self.scope!r}: ci_lower {self.ci_lower} is above "
                f"ci_upper {self.ci_upper}"
            )
        return self


class MetricTable(Provenance):
    rows: list[MetricRow]

    @model_validator(mode="after")
    def _unique(self) -> MetricTable:
        seen: set[tuple[str, str]] = set()
        for i, row in enumerate(self.rows):
            key = (row.metric, row.scope)
            if key in seen:
                raise ValueError(f"field 'rows[{i}]': duplicate (metric, scope) {key}")
            seen.add(key)
        return self

    def row(self, metric: str, scope: str = POOLED_SCOPE) -> MetricRow:
        """The row of ``(metric, scope)``; ``ContractError`` when there is none."""
        for r in self.rows:
            if r.metric == metric and r.scope == scope:
                return r
        raise ContractError(f"metric table {self.run_id}/{self.aggregation}: no row {metric!r}")


def metric_table_paths(out: str | Path, run_id: str, aggregation: str) -> tuple[Path, Path]:
    """``(<out>/<run-id>/<aggregation>.json, <out>/<run-id>/<aggregation>.csv)``."""
    base = Path(out) / run_id / aggregation
    return base.with_name(aggregation + JSON_SUFFIX), base.with_name(aggregation + CSV_SUFFIX)


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def csv_text(table: MetricTable) -> str:
    """The CSV content of ``table`` (LF line ends, header ``CSV_COLUMNS``)."""
    provenance = table.model_dump(include=set(PROVENANCE_FIELDS))
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in table.rows:
        values = {**row.model_dump(), **provenance}
        writer.writerow([_cell(values[c]) for c in CSV_COLUMNS])
    return buffer.getvalue()


def write_metric_table(out: str | Path, table: MetricTable) -> tuple[Path, Path]:
    """Write the JSON and the CSV of ``table``; refuse to overwrite either. Return both paths."""
    json_path, csv_path = metric_table_paths(out, table.run_id, table.aggregation)
    for p in (json_path, csv_path):
        if p.exists():
            raise ContractError(f"{p}: file already exists; a contract file is never overwritten")
    write_json(json_path, dump_model(table))
    csv_path.write_bytes(csv_text(table).encode("utf-8"))
    return json_path, csv_path


def read_metric_table(
    path: str | Path, *, config_hash: str | None, split_hash: str | None
) -> MetricTable:
    """Read the JSON file of a metric table (schema version, fields, then the two hashes)."""
    return load_model(path, MetricTable, config_hash=config_hash, split_hash=split_hash)


def _parse_cell(path: Path, line: int, column: str, text: str) -> object:
    if text == "":
        return None
    try:
        if column in _INT_COLUMNS:
            return int(text)
        if column in _FLOAT_COLUMNS:
            return float(text)
    except ValueError as exc:
        raise ContractError(f"{path}: line {line}, field {column!r}: {exc}") from exc
    return text


def read_metric_table_csv(
    path: str | Path, *, config_hash: str | None, split_hash: str | None
) -> MetricTable:
    """Read the CSV file of a metric table into the same model as :func:`read_metric_table`."""
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"{path}: file is missing")
    lines = list(csv.reader(io.StringIO(path.read_bytes().decode("utf-8"))))
    if not lines or tuple(lines[0]) != CSV_COLUMNS:
        raise ContractError(f"{path}: header is not {list(CSV_COLUMNS)}")
    if len(lines) < 2:
        raise ContractError(f"{path}: field 'rows': the table has no row")
    records = []
    for number, cells in enumerate(lines[1:], start=2):
        if len(cells) != len(CSV_COLUMNS):
            raise ContractError(f"{path}: line {number} has {len(cells)} cells")
        records.append(
            {c: _parse_cell(path, number, c, t) for c, t in zip(CSV_COLUMNS, cells, strict=True)}
        )
    provenance = {k: records[0][k] for k in PROVENANCE_FIELDS}
    for number, record in enumerate(records, start=2):
        if any(record[k] != provenance[k] for k in PROVENANCE_FIELDS):
            raise ContractError(f"{path}: line {number}: provenance differs from line 2")
    rows = [{k: v for k, v in r.items() if k in ROW_COLUMNS and v is not None} for r in records]
    for r in rows:
        r.setdefault("note", "")
    table = validate_model(path, MetricTable, {**provenance, "rows": rows})
    check_hashes(path, table, config_hash=config_hash, split_hash=split_hash)
    return table
