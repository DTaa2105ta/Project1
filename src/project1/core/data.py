"""Casting_class1..3 data loading, driven by ``split.json`` (task #16).

``CastingDataset(root, split_file, subset, resolution)`` is a map-style dataset that returns,
for every image, a dict::

    {"image": float32 tensor (3, R, R) in [0, 1],   # RGB, no mean/std normalization
     "mask": uint8 tensor (1, R, R) with values {0, 1},
     "label": int, 0 = good, 1 = defective,
     "id": str, path relative to the dataset root, forward slashes (owned by task #8),
     "class_name": str, "Casting_class1" .. "Casting_class3"}

**No augmentation and no normalization statistics here.** Training transforms and normalization
belong to the Dinomaly2 adapter (#17, #20); this class only reads, resizes and filters.

Subsets
-------
* ``train``: every image in ``<class>/train/good`` of the three classes (label 0). No entry in
  ``split.json`` is needed (the split file has no train images).
* ``dev`` / ``holdout``: the official test images that ``split.json`` assigns to that set, good
  and defective. Only the requested set is opened.

Resizing (resolution = any positive multiple of 14, passed in from the config)
-----------------------------------------------------------------------------
Image and mask are resized to a square ``R x R`` (the dataset's images are square).

* Image: RGB, Pillow **bicubic** (antialiased when reducing), 8-bit, then scaled to [0, 1].
* Mask: binarised at the native size (pixel value > 127), resized as a float image with Pillow
  **bilinear** (antialiased, i.e. an area-weighted average when reducing) and re-binarised at
  ``>= 0.5``. This is the rule task #5 used for its "region area in patches" figures, so the
  numbers agree. The mask therefore stays binary. A defect smaller than about half an output
  pixel can vanish: such a defective image is **kept** and listed in ``empty_mask_ids`` (and
  in one warning log line); nothing is dropped silently.
* Good images have an all-zero mask (no mask file is read for them).

Holdout discipline (plan 7.3, CLAUDE.md)
----------------------------------------
``subset="holdout"`` raises :class:`HoldoutAccessError` unless ``allow_holdout=True`` (only
task #37 passes it). Each allowed open appends one JSON line (count, UTC timestamp, number of
images, split hash) to ``holdout_log`` **before** any holdout file is touched. Construction with
``dev`` or ``train`` never reads a holdout image.

``split.json``'s sha256 is verified on load (``project1.split.document_hash``); a mismatch
raises ``ValueError``. Image order is deterministic: sorted by image id.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from project1.core.split import CLASSES, FORMAT_VERSION, IMG_EXTS, LABELS, document_hash

try:  # torch lives in the `dl` dependency group; CPU CI has none (see pyproject.toml)
    from torch.utils.data import Dataset as _DatasetBase
except ImportError:
    _DatasetBase = object

logger = logging.getLogger(__name__)

SUBSETS = ("train", "dev", "holdout")
PATCH = 14
MASK_SUFFIX = "_mask"
MASK_EXT = ".png"
MASK_THRESHOLD = 127  # native mask: value > 127 is defect (same as task #5)
MASK_KEEP = 0.5  # resized mask: value >= 0.5 is defect (same as task #5)
LABEL_VALUE = {"good": 0, "defective": 1}
DEFAULT_HOLDOUT_LOG = Path("holdout_access.jsonl")


class HoldoutAccessError(RuntimeError):
    """The holdout was requested without ``allow_holdout=True``."""


@dataclass(frozen=True)
class Sample:
    """One image of a subset: where it is and what it is."""

    id: str
    class_name: str
    label: int
    path: Path
    mask_path: Path | None  # None for good images


def check_resolution(resolution: int) -> int:
    """Return ``resolution`` if it is a positive multiple of 14 (an ``int``), else raise."""
    if (
        isinstance(resolution, bool)
        or not isinstance(resolution, int | np.integer)
        or resolution <= 0
        or resolution % PATCH != 0
    ):
        raise ValueError(f"resolution must be a positive multiple of {PATCH}, got {resolution!r}")
    return int(resolution)


def resize_image(image: Image.Image, resolution: int) -> np.ndarray:
    """RGB image -> float32 array ``(3, R, R)`` in [0, 1], Pillow bicubic (see module docs)."""
    rgb = image.convert("RGB").resize((resolution, resolution), Image.Resampling.BICUBIC)
    return np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0


def resize_mask(mask: np.ndarray, resolution: int) -> np.ndarray:
    """Binary mask ``(H, W)`` (bool) -> uint8 ``(R, R)`` of {0, 1}: bilinear float, ``>= 0.5``."""
    img = Image.fromarray(mask.astype(np.float32), mode="F")
    small = np.asarray(img.resize((resolution, resolution), Image.Resampling.BILINEAR))
    return (small >= MASK_KEEP).astype(np.uint8)


def read_mask(path: Path) -> np.ndarray:
    """Native-size binary mask (bool) from a mask file (pixel value > 127)."""
    with Image.open(path) as m:
        return np.asarray(m.convert("L")) > MASK_THRESHOLD


def load_split(split_file: str | Path) -> dict:
    """Read ``split.json`` and verify its stored sha256. Raises ``ValueError`` on any problem."""
    path = Path(split_file)
    doc = json.loads(path.read_bytes().decode("utf-8"))
    if doc.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported split format_version {doc.get('format_version')!r}")
    if doc.get("sha256") != document_hash(doc):
        raise ValueError(f"{path}: stored sha256 does not match its content")
    return doc


def record_holdout_access(log_path: Path, n_images: int, split_sha256: str) -> int:
    """Append one holdout-open record to ``log_path``; return this open's ordinal (1, 2, ...)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    count = 1
    if log_path.exists():
        count += sum(
            1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    entry = {
        "count": count,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "subset": "holdout",
        "n_images": n_images,
        "split_sha256": split_sha256,
    }
    with log_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return count


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _train_samples(root: Path, classes: Sequence[str]) -> list[Sample]:
    samples = []
    for cls in classes:
        folder = root / cls / "train" / "good"
        if not folder.is_dir():
            raise FileNotFoundError(f"missing train folder: {folder}")
        samples += [
            Sample(p.relative_to(root).as_posix(), cls, 0, p, None) for p in _images_in(folder)
        ]
    return samples


def _split_samples(root: Path, doc: dict, subset: str) -> list[Sample]:
    """Samples of the split set ``subset``; also flags test files that are not in the split."""
    listed: set[str] = set()
    samples: list[Sample] = []
    for cls in doc["classes"]:
        for entry in doc["images"][cls]:
            image_id, label = entry["id"], entry["label"]
            if image_id in listed:
                raise ValueError(f"{image_id}: listed more than once in split.json")
            listed.add(image_id)
            if entry["set"] != subset:
                continue
            if label not in LABELS:
                raise ValueError(f"{image_id}: unknown label {label!r} in split file")
            parts = image_id.split("/")
            if len(parts) != 4 or parts[:3] != [cls, "test", label]:
                raise ValueError(
                    f"{image_id}: id does not look like '{cls}/test/{label}/<file>' "
                    "(the split entry's class or label disagrees with its id)"
                )
            path = root / image_id
            if not path.is_file():
                raise FileNotFoundError(f"{image_id}: listed in split.json but not found: {path}")
            mask_path = None
            if label == "defective":
                mask_name = Path(parts[3]).stem + MASK_SUFFIX + MASK_EXT
                mask_path = root / cls / "ground_truth" / "defective" / mask_name
                if not mask_path.is_file():
                    raise FileNotFoundError(
                        f"{image_id}: defective image has no mask file (expected {mask_path})"
                    )
            samples.append(Sample(image_id, cls, LABEL_VALUE[label], path, mask_path))

    unlisted = []
    for cls in doc["classes"]:
        for label in LABELS:
            folder = root / cls / "test" / label
            if folder.is_dir():
                unlisted += [
                    p.relative_to(root).as_posix()
                    for p in _images_in(folder)
                    if p.relative_to(root).as_posix() not in listed
                ]
    if unlisted:
        logger.warning(
            "%d test file(s) on disk are not in split.json and are ignored: %s%s",
            len(unlisted),
            ", ".join(unlisted[:5]),
            " ..." if len(unlisted) > 5 else "",
        )
    return samples


def _check_sizes(samples: Sequence[Sample]) -> None:
    """Image and mask must have the same native size (reads headers only)."""
    for s in samples:
        if s.mask_path is None:
            continue
        with Image.open(s.path) as im, Image.open(s.mask_path) as m:
            if im.size != m.size:
                raise ValueError(
                    f"{s.id}: mask size {m.size} differs from image size {im.size} ({s.mask_path})"
                )


class CastingDataset(_DatasetBase):
    """Map-style dataset of Casting_class1..3 images for ``train``, ``dev`` or ``holdout``.

    Args:
        root: dataset root (the ``HSS-IAD`` folder).
        split_file: path of ``split.json`` (its sha256 is verified).
        subset: ``"train"``, ``"dev"`` or ``"holdout"``.
        resolution: side of the square output, a positive multiple of 14 (from the config).
        allow_holdout: must be ``True`` to open ``"holdout"``; only task #37 sets it.
        holdout_log: JSON-lines file that records each allowed holdout open.

    Attributes:
        samples: the subset's :class:`Sample` entries, sorted by image id.
        empty_mask_ids: ids of defective images whose mask has no positive pixel left at
            ``resolution`` (kept in the dataset, reported once in a warning log line).

    No augmentation, no normalization (see the module docstring). Errors name the image id.
    """

    def __init__(
        self,
        root: str | Path,
        split_file: str | Path,
        subset: str,
        resolution: int,
        *,
        allow_holdout: bool = False,
        holdout_log: str | Path = DEFAULT_HOLDOUT_LOG,
    ) -> None:
        if subset not in SUBSETS:
            raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
        self.resolution = check_resolution(resolution)
        self.subset = subset
        self.root = Path(root)
        doc = load_split(split_file)
        self.split_sha256: str = doc["sha256"]
        if subset == "holdout" and allow_holdout is not True:
            raise HoldoutAccessError(
                "the holdout is opened once, at the end, by task #37 (plan 7.3); "
                "pass allow_holdout=True only there"
            )
        if subset == "train":
            samples = _train_samples(self.root, doc.get("classes", CLASSES))
        else:
            if subset == "holdout":
                n = sum(e["set"] == "holdout" for c in doc["classes"] for e in doc["images"][c])
                count = record_holdout_access(Path(holdout_log), n, self.split_sha256)
                logger.warning("HOLDOUT opened (access #%d, %d images)", count, n)
            samples = _split_samples(self.root, doc, subset)
        self.samples: list[Sample] = sorted(samples, key=lambda s: s.id)
        _check_sizes(self.samples)
        self.empty_mask_ids: tuple[str, ...] = self._find_empty_masks()
        if self.empty_mask_ids:
            logger.warning(
                "%d defective mask(s) are empty at %dpx (kept in the dataset): %s",
                len(self.empty_mask_ids),
                self.resolution,
                ", ".join(self.empty_mask_ids),
            )

    def _find_empty_masks(self) -> tuple[str, ...]:
        empty = []
        for s in self.samples:
            if (
                s.mask_path is not None
                and not resize_mask(read_mask(s.mask_path), self.resolution).any()
            ):
                empty.append(s.id)
        return tuple(empty)

    @property
    def ids(self) -> list[str]:
        """Image ids in dataset order."""
        return [s.id for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def get_arrays(self, index: int) -> dict:
        """Torch-free item: the same dict as ``__getitem__`` with numpy arrays."""
        s = self.samples[index]
        with Image.open(s.path) as im:
            image = resize_image(im, self.resolution)
        if s.mask_path is None:
            mask = np.zeros((self.resolution, self.resolution), dtype=np.uint8)
        else:
            mask = resize_mask(read_mask(s.mask_path), self.resolution)
        return {
            "image": image,
            "mask": mask[None],
            "label": s.label,
            "id": s.id,
            "class_name": s.class_name,
        }

    def __getitem__(self, index: int) -> dict:
        import torch

        item = self.get_arrays(index)
        item["image"] = torch.from_numpy(item["image"])
        item["mask"] = torch.from_numpy(item["mask"])
        return item


# --------------------------------------------------------------------------------------------------
# K2b arm A2m: native-scale crops (``_docs/kaizen/k2b.md`` section 3, Amendments 1 (a) and 2)
# --------------------------------------------------------------------------------------------------

CROP_MODES = ("uniform", "center", "full")


def crop_origin_range(native: int, crop: int) -> int:
    """Valid crop origins per axis (``native - crop + 1``); raises if the crop is larger."""
    if crop > native:
        raise ValueError(f"crop {crop} is larger than the native side {native}")
    return native - crop + 1


def tile_origins(native: int, crop: int, stride: int) -> list[int]:
    """Tile origins per axis: ``0, stride, 2*stride, ...`` and a last tile moved inside the image.

    ``tile_origins(1024, 518, 259) == [0, 259, 506]`` (k2b.md section 3). Every pixel is covered.
    """
    crop_origin_range(native, crop)
    out = list(range(0, native - crop + 1, stride))
    if out[-1] != native - crop:
        out.append(native - crop)
    return out


def to_float_image(image: Image.Image) -> np.ndarray:
    """RGB image -> float32 ``(3, H, W)`` in [0, 1], no resize."""
    return np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0


class NativeCropDataset(CastingDataset):
    """Casting images at their **native** size (no resize), for k2b arm A2m.

    * ``mode="uniform"`` (training): every ``__getitem__`` draws a crop origin uniformly over the
      ``native - crop + 1`` valid positions per axis with ``torch.randint`` (the DataLoader seeds
      each worker from its generator, so a run is reproducible from its seed). No DISthresh, no
      other prior (Amendment 1 (a)).
    * ``mode="center"``: the centred crop (deterministic; the fixed batch of the load-back check).
    * ``mode="full"`` (inference): the whole native image; the caller tiles it.

    Holdout discipline, sorting and split verification are those of :class:`CastingDataset`
    (``crop`` is passed as its ``resolution``, a multiple of 14). Native images must be square.
    """

    def __init__(
        self,
        root: str | Path,
        split_file: str | Path,
        subset: str,
        crop: int,
        mode: str = "uniform",
        **kwargs,
    ) -> None:
        if mode not in CROP_MODES:
            raise ValueError(f"mode must be one of {CROP_MODES}, got {mode!r}")
        super().__init__(root, split_file, subset, crop, **kwargs)
        self.crop = self.resolution
        self.mode = mode

    def _native(self, index: int) -> tuple[np.ndarray, np.ndarray, Sample]:
        s = self.samples[index]
        with Image.open(s.path) as im:
            image = to_float_image(im)
        h, w = image.shape[1:]
        if h != w:
            raise ValueError(f"{s.id}: native image is {w} x {h}, not square")
        if s.mask_path is None:
            mask = np.zeros((h, w), dtype=np.uint8)
        else:
            mask = read_mask(s.mask_path).astype(np.uint8)
        return image, mask, s

    def get_arrays(self, index: int, origin: tuple[int, int] | None = None) -> dict:
        """Item at native scale. ``origin`` = (y, x) of the crop; default per ``mode``
        (``uniform`` needs an explicit origin here: ``__getitem__`` draws it)."""
        image, mask, s = self._native(index)
        native = image.shape[1]
        if self.mode == "full":
            y = x = None
        else:
            if origin is None:
                if self.mode == "uniform":
                    raise ValueError("uniform mode: pass an origin (drawn in __getitem__)")
                c = (native - self.crop) // 2
                origin = (c, c)
            y, x = origin
            n = crop_origin_range(native, self.crop)
            if not (0 <= y < n and 0 <= x < n):
                raise ValueError(f"crop origin {origin} outside [0, {n})")
            image = image[:, y : y + self.crop, x : x + self.crop]
            mask = mask[y : y + self.crop, x : x + self.crop]
        return {
            "image": np.ascontiguousarray(image),
            "mask": np.ascontiguousarray(mask)[None],
            "label": s.label,
            "id": s.id,
            "class_name": s.class_name,
            "origin": (-1, -1) if y is None else (int(y), int(x)),
        }

    def __getitem__(self, index: int) -> dict:
        import torch

        origin = None
        if self.mode == "uniform":
            with Image.open(self.samples[index].path) as im:
                native = im.size[0]
            n = crop_origin_range(native, self.crop)
            origin = tuple(int(v) for v in torch.randint(0, n, (2,)))
        item = self.get_arrays(index, origin)
        item["image"] = torch.from_numpy(item["image"])
        item["mask"] = torch.from_numpy(item["mask"])
        item["origin"] = torch.tensor(item["origin"])
        return item
