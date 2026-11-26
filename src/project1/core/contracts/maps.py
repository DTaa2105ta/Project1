"""Anomaly maps (task #47): ``maps.npy`` plus ``maps_index.json`` in one run-slot directory.

Written by #21, read by #22, #28, #30, #33. The array has shape ``(n_images, MAP_GRID, MAP_GRID)``,
dtype ``MAP_DTYPE`` (float32, the model output precision; never cast on write or read), C order.
The grid is 256 x 256 **after the upstream post-processing** (bilinear to 256x256, Gaussian 5x5
sigma 4), the same at 392, 644 and 1022 px; maps are before any score aggregation. Row ``i`` of the
array is the image ``image_ids[i]`` of the index; ``image_ids`` are dev ids sorted ascending by
Unicode code point (the order of the rows of ``scores.json``), unique, checked with
``assert_dev_only``. A map with NaN or inf is an error.

The size of a run's maps is ``expected_map_bytes(n_images)`` (plus the .npy header), with
``n_images`` = ``dev_count(split)``; it is the same at the three resolutions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import model_validator

from project1.core.contracts.dev_only import assert_dev_only, split_sha256
from project1.core.contracts.provenance import (
    ContractError,
    ProvenanceBase,
    dump_model,
    fail,
    load_model,
    write_json,
)

MAP_GRID = 256
MAP_DTYPE = np.dtype(np.float32)
MAPS_FILE = "maps.npy"
MAPS_INDEX_FILE = "maps_index.json"


def expected_map_bytes(n_images: int) -> int:
    """Payload bytes of the map array (the .npy header, 128 bytes, comes on top)."""
    return n_images * MAP_GRID * MAP_GRID * MAP_DTYPE.itemsize


class MapsIndex(ProvenanceBase):
    image_ids: list[str]
    shape: list[int]
    dtype: str

    @model_validator(mode="after")
    def _consistent(self) -> MapsIndex:
        if len(set(self.image_ids)) != len(self.image_ids):
            first = next(i for i in self.image_ids if self.image_ids.count(i) > 1)
            raise ValueError(f"field 'image_ids': duplicate image id {first!r}")
        if self.dtype != MAP_DTYPE.name:
            raise ValueError(
                f"field 'dtype': is {self.dtype!r}, the contract is {MAP_DTYPE.name!r}"
            )
        if self.shape != [len(self.image_ids), MAP_GRID, MAP_GRID]:
            raise ValueError(
                f"field 'shape': is {self.shape}, expected "
                f"{[len(self.image_ids), MAP_GRID, MAP_GRID]} for {len(self.image_ids)} image ids"
            )
        return self


@dataclass(frozen=True)
class MapsData:
    index: MapsIndex
    maps: np.ndarray  # (n_images, MAP_GRID, MAP_GRID) float32; row i belongs to index.image_ids[i]


def _check_array(path: Path, maps: np.ndarray, n: int | None) -> None:
    if maps.dtype != MAP_DTYPE:
        raise fail(path, "dtype", f"is {maps.dtype}, the contract is {MAP_DTYPE} (no cast is done)")
    if (
        maps.ndim != 3
        or maps.shape[1:] != (MAP_GRID, MAP_GRID)
        or (n is not None and len(maps) != n)
    ):
        expected = (n if n is not None else "n_images", MAP_GRID, MAP_GRID)
        raise fail(path, "shape", f"is {maps.shape}, expected {expected}")
    if not np.isfinite(maps).all():
        bad = int(np.argwhere(~np.isfinite(maps))[0][0])
        raise fail(path, "values", f"map of row {bad} contains NaN or inf")


def write_maps(
    directory: str | Path,
    provenance: ProvenanceBase,
    image_ids: Sequence[str],
    maps: np.ndarray,
    *,
    split: Mapping[str, Any] | str | Path,
) -> None:
    """Write ``maps.npy`` and ``maps_index.json`` into ``directory``; never overwrites."""
    directory = Path(directory)
    npy, index_path = directory / MAPS_FILE, directory / MAPS_INDEX_FILE
    for p in (npy, index_path):
        if p.exists():
            raise ContractError(f"{p}: file already exists; a contract file is never overwritten")
    image_ids = list(image_ids)
    if not isinstance(maps, np.ndarray):
        raise fail(npy, "maps", f"must be a numpy array, got {type(maps).__name__}")
    if image_ids != sorted(image_ids):
        raise fail(index_path, "image_ids", "must be sorted ascending (the order of scores.json)")
    assert_dev_only(image_ids, split, source=f"{index_path}: field 'image_ids'")
    _check_array(npy, maps, len(image_ids))
    index = MapsIndex(
        **provenance.model_dump(),
        image_ids=image_ids,
        shape=list(maps.shape),
        dtype=maps.dtype.name,
    )
    directory.mkdir(parents=True, exist_ok=True)
    with npy.open("wb") as f:
        np.save(f, np.ascontiguousarray(maps), allow_pickle=False)
    write_json(index_path, dump_model(index))


def read_maps(
    directory: str | Path,
    *,
    split: Mapping[str, Any] | str | Path,
    config_hash: str | None,
    split_hash: str | None = None,
    mmap: bool = False,
) -> MapsData:
    """Read a map directory; dtype and shape are those of the files (checked, never cast)."""
    directory = Path(directory)
    npy = directory / MAPS_FILE
    if split_hash is None:
        split_hash = split_sha256(split)
    index = load_model(
        directory / MAPS_INDEX_FILE, MapsIndex, config_hash=config_hash, split_hash=split_hash
    )
    if index.image_ids != sorted(index.image_ids):
        raise fail(directory / MAPS_INDEX_FILE, "image_ids", "are not sorted ascending")
    assert_dev_only(
        index.image_ids, split, source=f"{directory / MAPS_INDEX_FILE}: field 'image_ids'"
    )
    if not npy.is_file():
        raise ContractError(f"{npy}: file is missing")
    try:
        maps = np.load(npy, mmap_mode="r" if mmap else None, allow_pickle=False)
    except (ValueError, OSError) as exc:
        raise ContractError(f"{npy}: not a readable .npy array ({exc})") from exc
    _check_array(npy, maps, len(index.image_ids))
    return MapsData(index=index, maps=maps)
