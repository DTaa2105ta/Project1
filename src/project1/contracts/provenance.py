"""Provenance block, versioning, errors and JSON I/O shared by every contract file (task #47).

The six provenance fields are **top-level keys** of every contract JSON file, never nested:
``schema_version``, ``run_id``, ``resolution``, ``aggregation`` (only where it applies),
``config_hash``, ``split_hash``. ``config_hash`` and ``split_hash`` are passed in by the caller; the
module computes neither. This module must not import ``project1.tracking`` (it imports mlflow);
the constants below are copies, guarded by a drift test.

Every reader fails with a :class:`ContractError` whose message starts with the file path and names
the field, never with a bare stack trace. Order of checks: file exists, valid JSON,
``schema_version`` known, fields valid, ``config_hash`` / ``split_hash`` equal the caller's values.

JSON files are written with sorted keys, indent 2, LF line ends, UTF-8, ``allow_nan=False``; floats
use ``repr`` (float64 round-trips exactly). No wall-clock time and no absolute path is written, so
two writes of the same content are byte-identical. A writer never overwrites an existing file.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

SCHEMA_VERSION = 1  # of the contract files; NOT tracking.SCHEMA_VERSION (the MLflow record layout)
RUN_KINDS = ("train", "inference", "metrics", "calibration", "check")  # copy of tracking.RUN_KINDS
NO_AGGREGATION = "none"  # MLflow spelling; contract files omit the field instead
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
PROVENANCE_FIELDS = (
    "schema_version",
    "run_id",
    "resolution",
    "aggregation",
    "config_hash",
    "split_hash",
)

Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]
NonNegative = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0)]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class ContractError(ValueError):
    """A contract file is missing, malformed, of an unknown version or inconsistent."""


def fail(path: str | Path, field: str, message: str) -> ContractError:
    """The error every reader raises: file, field, reason."""
    return ContractError(f"{path}: field {field!r}: {message}")


class ContractModel(BaseModel):
    """Base of every contract model: strict types, unknown fields are errors."""

    model_config = ConfigDict(extra="forbid", strict=True, populate_by_name=True)


class ProvenanceBase(ContractModel):
    """Provenance without ``aggregation`` (maps, scores, run metadata)."""

    schema_version: int = SCHEMA_VERSION
    run_id: str
    resolution: PositiveInt
    config_hash: str
    split_hash: str

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, v: int) -> int:
        if isinstance(v, bool) or v != SCHEMA_VERSION:
            raise ValueError(f"unknown schema_version {v!r}, this module knows {SCHEMA_VERSION}")
        return v

    @field_validator("run_id")
    @classmethod
    def _run_id(cls, v: str) -> str:
        if not RUN_ID_PATTERN.match(v):
            raise ValueError(f"{v!r} does not match {RUN_ID_PATTERN.pattern}")
        return v

    @field_validator("config_hash", "split_hash")
    @classmethod
    def _hash(cls, v: str) -> str:
        if not HASH_PATTERN.match(v):
            raise ValueError("must be 64 lowercase hex characters (sha256)")
        return v


class Provenance(ProvenanceBase):
    """Provenance with ``aggregation`` (thresholds file; metric table and exports of #22, #29)."""

    aggregation: str

    @field_validator("aggregation")
    @classmethod
    def _aggregation(cls, v: str) -> str:
        if not v or v == NO_AGGREGATION:
            raise ValueError(
                f"must be an entry of the config's aggregations; omit the field instead of "
                f"writing {NO_AGGREGATION!r}"
            )
        return v


def write_json(path: str | Path, data: Mapping[str, Any]) -> None:
    """Write ``data`` as canonical JSON; refuse to overwrite; create parent directories."""
    path = Path(path)
    if path.exists():
        raise ContractError(f"{path}: file already exists; a contract file is never overwritten")
    try:
        text = json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ContractError(
            f"{path}: cannot serialize ({exc}); NaN and inf are not allowed"
        ) from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((text + "\n").encode("utf-8"))


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object; ``ContractError`` for a missing file, bad JSON or a non-object."""
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"{path}: file is missing")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ContractError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ContractError(f"{path}: top level must be a JSON object")
    return data


def check_schema_version(path: str | Path, data: Mapping[str, Any]) -> None:
    """Fail naming the file and both versions when the version is missing or not known."""
    if "schema_version" not in data:
        raise fail(path, "schema_version", "is missing")
    found = data["schema_version"]
    if isinstance(found, bool) or not isinstance(found, int):
        raise fail(path, "schema_version", f"must be an integer, got {found!r}")
    if found != SCHEMA_VERSION:
        raise ContractError(
            f"{path}: field 'schema_version': file has version {found}, this reader knows "
            f"version {SCHEMA_VERSION}"
        )


def check_hashes(
    path: str | Path,
    found: ProvenanceBase,
    *,
    config_hash: str | None,
    split_hash: str | None,
) -> None:
    """Compare the file's hashes with the caller's; ``None`` skips that comparison."""
    for name, expected in (("config_hash", config_hash), ("split_hash", split_hash)):
        actual = getattr(found, name)
        if expected is not None and actual != expected:
            raise fail(path, name, f"file has {actual}, expected {expected} (the {name} differs)")


def format_validation_error(path: str | Path, exc: ValidationError) -> ContractError:
    """Turn a pydantic error into a message naming the file and the field."""
    parts = []
    for err in exc.errors()[:3]:
        field = ".".join(str(p) for p in err["loc"]) or "(file)"
        if err["type"] == "missing":
            reason = "is missing"
        elif err["type"] == "extra_forbidden":
            reason = "is not a field of this contract"
        else:
            reason = err["msg"].removeprefix("Value error, ")
        parts.append(f"field {field!r}: {reason}")
    return ContractError(f"{path}: " + "; ".join(parts))


def validate_model[M: ContractModel](
    path: str | Path, model: type[M], data: Mapping[str, Any]
) -> M:
    """``model.model_validate(data)`` with errors naming the file and the field."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise format_validation_error(path, exc) from exc


def load_model[M: ContractModel](
    path: str | Path,
    model: type[M],
    *,
    config_hash: str | None,
    split_hash: str | None,
) -> M:
    """Read ``path`` into ``model``: JSON, schema version, fields, then the two hashes."""
    data = read_json(path)
    check_schema_version(path, data)
    loaded = validate_model(path, model, data)
    if isinstance(loaded, ProvenanceBase):
        check_hashes(path, loaded, config_hash=config_hash, split_hash=split_hash)
    return loaded


def dump_model(model: ContractModel) -> dict[str, Any]:
    """The JSON object of a model: aliases used, ``None`` fields (inapplicable) omitted."""
    return model.model_dump(mode="python", by_alias=True, exclude_none=True)
