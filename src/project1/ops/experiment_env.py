"""Experiment overrides of the training job, read from ``P1_*`` environment variables.

Owner decision 2026-11-26 (plan section 14): the training job of #20 (``modal_jobs/train_392.py``)
can train other cells and kaizen variants (resolution, backbone, steps, GPU, cap) without editing
its constants. Modal evaluates ``@app.function(gpu=..., timeout=...)`` when the module is imported,
so the values come from the environment, which is read at import time both locally and (through the
image's ``env``) inside the container. With no ``P1_*`` variable set, every value is the #20
baseline value and the job behaves exactly as before.

Rules:

* Any override needs ``P1_EXPERIMENT``: a short lowercase name that becomes the run-id prefix and
  the results folder ``reports/experiments/<name>/results``, so a variant never writes into the
  baseline's results and the "one training per results folder" rule still holds per experiment.
* The resolution must be an entry of the frozen config's ``resolutions`` (checked in the job's
  preflight, which has the config); the frozen config itself is never changed.
* ``P1_ALLOW_NO_ESTIMATE=1`` lets a run start without a measured smoke step time for its exact
  (GPU, backbone, resolution); the worst case is still bounded by the timeout from the cap.

Stdlib only, so CPU tests and CI need neither Modal nor torch.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

PREFIX = "P1_"
KEYS = (
    "P1_EXPERIMENT",
    "P1_RESOLUTION",
    "P1_BACKBONE",
    "P1_STEPS",
    "P1_GPU",
    "P1_CAP_USD",
    "P1_ALLOW_NO_ESTIMATE",
)
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9]{0,15}$")
RESERVED_NAMES = frozenset({"baseline", "smoke"})
BACKBONES = frozenset({"dinov2reg_vit_small_14", "dinov2reg_vit_base_14"})
MODAL_MAX_TIMEOUT_S = 86_400  # Modal's maximum function timeout (24 h)


class OverrideError(ValueError):
    """A ``P1_*`` value is invalid; the job must not start."""


@dataclass(frozen=True)
class Overrides:
    """Validated overrides; ``None`` means "keep the #20 baseline value"."""

    experiment: str | None = None
    resolution: int | None = None
    backbone: str | None = None
    steps: int | None = None
    gpu: str | None = None
    cap_usd: float | None = None
    allow_no_estimate: bool = False
    env: dict[str, str] = field(default_factory=dict)  # the raw values, baked into the image

    @property
    def active(self) -> bool:
        return self.experiment is not None


def _positive_int(key: str, raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise OverrideError(f"{key}={raw!r} is not an integer") from exc
    if value <= 0:
        raise OverrideError(f"{key}={raw!r} must be positive")
    return value


def read_overrides(environ: Mapping[str, str]) -> Overrides:
    """Parse the ``P1_*`` variables of ``environ``; empty strings count as unset."""
    raw = {k: v.strip() for k, v in environ.items() if k.startswith(PREFIX) and v.strip()}
    unknown = sorted(set(raw) - set(KEYS))
    if unknown:
        raise OverrideError(f"unknown variable(s) {unknown}; known: {list(KEYS)}")
    if not raw:
        return Overrides()
    name = raw.get("P1_EXPERIMENT")
    if name is None:
        raise OverrideError(f"{sorted(raw)} set without P1_EXPERIMENT; every override needs one")
    if not NAME_PATTERN.match(name) or name in RESERVED_NAMES:
        raise OverrideError(
            f"P1_EXPERIMENT={name!r} must match {NAME_PATTERN.pattern} and not be one of "
            f"{sorted(RESERVED_NAMES)}"
        )
    backbone = raw.get("P1_BACKBONE")
    if backbone is not None and backbone not in BACKBONES:
        raise OverrideError(f"P1_BACKBONE={backbone!r} is not one of {sorted(BACKBONES)}")
    cap = None
    if "P1_CAP_USD" in raw:
        try:
            cap = float(raw["P1_CAP_USD"])
        except ValueError as exc:
            raise OverrideError(f"P1_CAP_USD={raw['P1_CAP_USD']!r} is not a number") from exc
        if not cap > 0:
            raise OverrideError(f"P1_CAP_USD={raw['P1_CAP_USD']!r} must be positive")
    flag = raw.get("P1_ALLOW_NO_ESTIMATE", "0")
    if flag not in ("0", "1"):
        raise OverrideError(f"P1_ALLOW_NO_ESTIMATE={flag!r} must be 0 or 1")
    return Overrides(
        experiment=name,
        resolution=_positive_int("P1_RESOLUTION", raw["P1_RESOLUTION"])
        if "P1_RESOLUTION" in raw
        else None,
        backbone=backbone,
        steps=_positive_int("P1_STEPS", raw["P1_STEPS"]) if "P1_STEPS" in raw else None,
        gpu=raw.get("P1_GPU"),
        cap_usd=cap,
        allow_no_estimate=flag == "1",
        env=dict(sorted(raw.items())),
    )


def check_resolution(resolution: int | None, frozen: list[int] | tuple[int, ...]) -> None:
    """Raise when an overridden resolution is not an entry of the frozen config."""
    if resolution is not None and resolution not in frozen:
        raise OverrideError(
            f"P1_RESOLUTION={resolution} is not in the frozen config resolutions {list(frozen)}"
        )
