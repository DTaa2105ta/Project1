"""Run metadata (task #47): two files, because the training record is immutable.

``run_metadata.json`` (training side) is written once by #20 beside the checkpoint and never
rewritten. ``inference_metadata.json`` is written by #21 in the ``attempt-<n>`` directory next to
the maps and scores; a re-run writes a new attempt. The inference file does not copy the training
fields: a reader joins them by ``run_id``. Both carry the provenance block without ``aggregation``.

``seed`` is the **training seed** of the run that produced the checkpoint: a per-run parameter, not
``split.seed`` and not a bootstrap or resample seed. ``checkpoint`` is a path relative to the
Volume root (``paths.checkpoint_relpath``); no absolute path is ever stored.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from pydantic import field_validator

from project1.core.contracts.provenance import (
    NonNegative,
    PositiveInt,
    ProvenanceBase,
    dump_model,
    load_model,
    write_json,
)

_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")


def _git_sha(v: str) -> str:
    if not _GIT_SHA.match(v):
        raise ValueError("must be a 40-character lowercase git commit hash")
    return v


class TrainMetadata(ProvenanceBase):
    submodule_commit: str
    git_commit: str
    git_dirty: bool
    seed: int
    backbone: str
    steps: PositiveInt
    gpu_type: str
    price_usd_per_second: NonNegative
    cuda_alloc_conf: str
    wall_seconds: NonNegative
    gpu_hours: NonNegative
    cost_usd: NonNegative
    checkpoint: str

    @field_validator("submodule_commit", "git_commit")
    @classmethod
    def _sha(cls, v: str) -> str:
        return _git_sha(v)

    @field_validator("seed")
    @classmethod
    def _seed(cls, v: int) -> int:
        if isinstance(v, bool):
            raise ValueError("must be an integer")
        return v

    @field_validator("checkpoint")
    @classmethod
    def _relative(cls, v: str) -> str:
        p = PurePosixPath(v)
        if "\\" in v or p.is_absolute() or ".." in p.parts or not v:
            raise ValueError(
                f"{v!r} must be a relative path with forward slashes, relative to the Volume root"
            )
        return v


class InferenceMetadata(ProvenanceBase):
    attempt: PositiveInt
    git_commit: str
    git_dirty: bool
    gpu_type: str
    price_usd_per_second: NonNegative
    cuda_alloc_conf: str
    n_images: PositiveInt
    latency_median_seconds: NonNegative  # per image, warm, batch size 1 (as #21 defines)
    peak_vram_gib: NonNegative
    wall_seconds: NonNegative
    gpu_hours: NonNegative
    cost_usd: NonNegative

    @field_validator("git_commit")
    @classmethod
    def _sha(cls, v: str) -> str:
        return _git_sha(v)


TRAIN_METADATA_FIELDS = tuple(TrainMetadata.model_fields)
INFERENCE_METADATA_FIELDS = tuple(InferenceMetadata.model_fields)


def write_train_metadata(path: str | Path, metadata: TrainMetadata) -> None:
    write_json(path, dump_model(metadata))


def read_train_metadata(
    path: str | Path, *, config_hash: str | None, split_hash: str | None
) -> TrainMetadata:
    return load_model(path, TrainMetadata, config_hash=config_hash, split_hash=split_hash)


def write_inference_metadata(path: str | Path, metadata: InferenceMetadata) -> None:
    write_json(path, dump_model(metadata))


def read_inference_metadata(
    path: str | Path, *, config_hash: str | None, split_hash: str | None
) -> InferenceMetadata:
    return load_model(path, InferenceMetadata, config_hash=config_hash, split_hash=split_hash)
