"""Where contract files live on the Modal Volume and in the local mirror (task #47).

Volume ``RUNS_VOLUME``::

    checkpoints/<run-id>/model.pt, run_metadata.json            (written by #20)
    outputs/<run-id>/attempt-<n>/maps.npy, maps_index.json, scores.json,
                                 inference_metadata.json         (written by #21)

The local mirror has the same layout under ``LOCAL_ROOT``
(``modal volume get project1-runs / runs``).
Every function takes a configurable ``root``. A re-run of an inference slot writes a new
``attempt-<n>`` directory (``next_attempt``); nothing is overwritten.
"""

from __future__ import annotations

import re
from pathlib import Path

from project1.core.contracts.provenance import RUN_ID_PATTERN, ContractError

RUNS_VOLUME = "project1-runs"
LOCAL_ROOT = "runs"
FIRST_ATTEMPT = 1  # copy of tracking.FIRST_ATTEMPT
CHECKPOINT_DIR_PATTERN = "checkpoints/{run_id}"
OUTPUT_DIR_PATTERN = "outputs/{run_id}/attempt-{attempt}"
ATTEMPT_DIR_PATTERN = re.compile(r"^attempt-([1-9][0-9]*)$")
MODEL_FILE = "model.pt"
RUN_METADATA_FILE = "run_metadata.json"
INFERENCE_METADATA_FILE = "inference_metadata.json"


def _check_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.match(run_id):
        raise ContractError(f"run_id {run_id!r} does not match {RUN_ID_PATTERN.pattern}")
    return run_id


def checkpoint_relpath(run_id: str) -> str:
    """Path of the checkpoint relative to the Volume root (the ``checkpoint`` field)."""
    return f"{CHECKPOINT_DIR_PATTERN.format(run_id=_check_run_id(run_id))}/{MODEL_FILE}"


def checkpoint_dir(run_id: str, root: str | Path = LOCAL_ROOT) -> Path:
    return Path(root) / CHECKPOINT_DIR_PATTERN.format(run_id=_check_run_id(run_id))


def output_dir(run_id: str, attempt: int, root: str | Path = LOCAL_ROOT) -> Path:
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < FIRST_ATTEMPT:
        raise ContractError(f"attempt must be an integer >= {FIRST_ATTEMPT}, got {attempt!r}")
    return Path(root) / OUTPUT_DIR_PATTERN.format(run_id=_check_run_id(run_id), attempt=attempt)


def next_attempt(run_id: str, root: str | Path = LOCAL_ROOT) -> int:
    """Highest existing ``attempt-<n>`` of the run plus one (``FIRST_ATTEMPT`` when none)."""
    parent = output_dir(run_id, FIRST_ATTEMPT, root).parent
    found = [
        int(m.group(1))
        for p in (parent.iterdir() if parent.is_dir() else [])
        if (m := ATTEMPT_DIR_PATTERN.match(p.name))
    ]
    return max(found, default=FIRST_ATTEMPT - 1) + 1
