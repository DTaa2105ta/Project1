"""The holdout refusal shared by every reader and writer of per-image results (task #47).

``assert_dev_only`` reads names from ``split.json`` only (``images.<class>[].id`` and ``.set``); it
never opens an image. ``split`` is the loaded ``split.json`` mapping or a path to it. The ids are
checked in the order given and the first offending id is named: an id whose set is not ``dev`` (the
holdout) or that is not in the split at all.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from project1.core.contracts.provenance import ContractError
from project1.core.split import FORMAT_VERSION

DEV = "dev"
HOLDOUT = "holdout"


def load_split(split: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    """The split document; ``ContractError`` when unreadable or of another ``format_version``."""
    if not isinstance(split, Mapping):
        path = Path(split)
        try:
            split = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ContractError(f"{path}: cannot read the split file ({exc})") from exc
    if split.get("format_version") != FORMAT_VERSION:
        raise ContractError(
            f"split.json: field 'format_version': is {split.get('format_version')!r}, "
            f"this module reads {FORMAT_VERSION}"
        )
    if not isinstance(split.get("images"), Mapping):
        raise ContractError("split.json: field 'images': is missing or not an object")
    return split


def split_index(split: Mapping[str, Any] | str | Path) -> dict[str, dict[str, str]]:
    """``image id -> {"class", "label", "set"}`` (strings as in ``split.json``)."""
    doc = load_split(split)
    index: dict[str, dict[str, str]] = {}
    for cls, entries in doc["images"].items():
        for entry in entries:
            index[entry["id"]] = {"class": cls, "label": entry["label"], "set": entry["set"]}
    return index


def split_sha256(split: Mapping[str, Any] | str | Path) -> str | None:
    """The ``sha256`` key of ``split.json`` (the ``split_hash`` of a result file), if present."""
    return load_split(split).get("sha256")


def dev_count(split: Mapping[str, Any] | str | Path) -> int:
    """Number of dev images of the split (the ``n_images`` of ``expected_map_bytes``)."""
    return sum(1 for v in split_index(split).values() if v["set"] == DEV)


def assert_dev_only(
    image_ids: Iterable[str],
    split: Mapping[str, Any] | str | Path,
    *,
    source: str = "image_ids",
) -> None:
    """Raise ``ContractError`` naming the first id that is holdout or not in the split."""
    index = split_index(split)
    for position, image_id in enumerate(image_ids):
        entry = index.get(image_id)
        if entry is None:
            raise ContractError(
                f"{source}[{position}]: image id {image_id!r} is not in split.json; "
                "only dev images may appear in a result file"
            )
        if entry["set"] != DEV:
            raise ContractError(
                f"{source}[{position}]: image id {image_id!r} is in the {entry['set']!r} set; "
                "only dev images may appear in a result file (the holdout is never used here)"
            )
