"""Modal prices, cost and budget helpers, and the file hash the jobs record (moved verbatim from
``analysis.smoke_test``, ``analysis.smoke_report`` and ``analysis.volume_counts``, Refs #38).

Cost convention: ``usd = seconds * price_per_second``, GPU + reserved CPU + reserved memory
lines of the Modal bill. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

# T4 price, source: https://modal.com/pricing, read 2026-11-25 (the page shows no effective date).
T4_USD_PER_SECOND = 0.000164

# Modal list prices read from https://modal.com/pricing on 2026-11-25 (the page shows no
# effective date). USD per second.
PRICE_SOURCE = "https://modal.com/pricing, read 2026-11-25 (the page shows no effective date)"
GPU_USD_PER_SECOND: dict[str, float] = {
    "T4": T4_USD_PER_SECOND,  # 0.000164
    "L4": 0.000222,
    "A10": 0.000306,
    "L40S": 0.000542,
    # Added 2026-11-26 for the experiment runs (plan section 14), same page, read 2026-11-26.
    "A100-80GB": 0.000694,
    "H100": 0.001097,
}
CPU_USD_PER_CORE_SECOND = 0.0000131  # physical core, as reserved by `cpu=`
MEM_USD_PER_GIB_SECOND = 0.00000222

# Owner cap for issue #17, counted against the $50 project cap.
ISSUE_CAP_USD = 3.00

# Container resources of the smoke job (reserved, hence billed for the whole job).
CPU_CORES = 4.0
MEMORY_GIB = 16
# A single job never runs longer than this, whatever the cap allows.
TIMEOUT_CEILING_S = 1500


def price_per_second(
    gpu: str, cpu_cores: float = CPU_CORES, memory_gib: float = MEMORY_GIB
) -> float:
    """GPU + reserved CPU + reserved memory, USD per second; ``KeyError`` for an unknown GPU."""
    return (
        GPU_USD_PER_SECOND[gpu]
        + cpu_cores * CPU_USD_PER_CORE_SECOND
        + memory_gib * MEM_USD_PER_GIB_SECOND
    )


def cost_usd(
    seconds: float, gpu: str, cpu_cores: float = CPU_CORES, memory_gib: float = MEMORY_GIB
) -> float:
    """Estimated Modal cost of ``seconds`` on ``gpu`` (GPU + CPU + memory lines)."""
    return seconds * price_per_second(gpu, cpu_cores, memory_gib)


def timeout_for(
    gpu: str,
    share_usd: float,
    ceiling_s: int = TIMEOUT_CEILING_S,
    cpu_cores: float = CPU_CORES,
    memory_gib: float = MEMORY_GIB,
) -> int:
    """Modal job timeout in seconds so that a job that hits it costs at most ``share_usd``.

    ``min(ceiling_s, floor(share_usd / price_per_second))``. Raises ``ValueError`` when that is
    less than 1 second (a zero or tiny budget share, or a zero ceiling): Modal cannot run such a
    job, and a timeout of 0 would look like "no limit" to a reader.
    """
    seconds = min(ceiling_s, int(share_usd / price_per_second(gpu, cpu_cores, memory_gib)))
    if seconds < 1:
        raise ValueError(
            f"a budget share of ${share_usd} on {gpu} (ceiling {ceiling_s} s) buys less than "
            "1 second; the job cannot be started"
        )
    return seconds


def can_launch(spent_usd: float, worst_case_usd: float, cap_usd: float = ISSUE_CAP_USD) -> bool:
    """True iff a job whose worst case is ``worst_case_usd`` still fits under ``cap_usd``."""
    return spent_usd + worst_case_usd <= cap_usd + 1e-12


def load_results(results_dir: Path) -> list[dict]:
    """All ``*.json`` result files of ``results_dir``, sorted by file name (= by run id)."""
    return [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*.json"))
    ]


def spent_so_far(results_dir: Path) -> float:
    """Sum of ``cost_usd_upper`` over the ``*.json`` result files in ``results_dir`` (0 if none).

    Uses the upper bound (wall-clock) so the budget check errs on the safe side. Failed runs
    count: they carry an upper-bound cost too (:func:`finalize_result`). A record without that
    field (or with ``null``) counts as 0.
    """
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        return 0.0
    return sum(float(r.get("cost_usd_upper") or 0.0) for r in load_results(results_dir))


MIB_PER_GIB = 1024


def gib(mib: float) -> float:
    """MiB to GiB (``/ 1024``)."""
    return mib / MIB_PER_GIB


def project_cost(
    *, base_step_seconds: float, base_tokens: int, tokens: int, steps: int, gpu: str
) -> dict:
    """[H] Cost of ``steps`` training steps at ``tokens`` patch tokens per image.

    Assumes the time of a step is linear in the number of patch tokens, so
    ``step_seconds = base_step_seconds * tokens / base_tokens``; model loading and inference are not
    included. Returns ``step_seconds``, ``seconds``, ``gpu_hours`` and ``usd``.
    """
    step_seconds = base_step_seconds * tokens / base_tokens
    seconds = step_seconds * steps
    return {
        "step_seconds": step_seconds,
        "seconds": seconds,
        "gpu_hours": seconds / 3600,
        "usd": seconds * price_per_second(gpu),
    }


def latest_by_key(results: Sequence[dict]) -> dict[tuple[str, str], dict]:
    """The latest successful run (by run id) of each ``(gpu, backbone)`` pair."""
    out: dict[tuple[str, str], dict] = {}
    for r in sorted((r for r in results if r.get("ok")), key=lambda r: r["run_id"]):
        out[(r["gpu"], r["backbone"])] = r
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def estimate_cost(seconds: float, price_per_second: float = T4_USD_PER_SECOND) -> dict:
    """GPU-hours and USD for ``seconds`` of GPU time (``usd = seconds * price_per_second``)."""
    return {"seconds": seconds, "gpu_hours": seconds / 3600, "usd": seconds * price_per_second}
