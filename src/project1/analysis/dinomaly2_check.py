"""Pin check and report helpers for the Dinomaly2 Modal check job (task #15).

Standard library only (no torch), so it runs locally and in CPU-only CI. The GPU job itself is
``modal_jobs/dinomaly2_check.py``.

Pin rule: ``third_party/Dinomaly2`` is a git submodule. It counts as *pinned* iff

1. the directory exists and holds the upstream code (``models/uad.py``),
2. the commit checked out there equals the commit recorded in the superproject's ``HEAD`` tree
   (the gitlink, ``git ls-tree HEAD third_party/Dinomaly2``), and
3. the submodule working tree has no local edits (``git status --porcelain`` is empty), because
   the upstream code must not be edited.

Cost convention is the one of ``project1.volume_counts``: ``usd = seconds * price_per_second``.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from project1.analysis.volume_counts import GPU_NAME, GPU_USD_PER_SECOND

SUBMODULE_PATH = "third_party/Dinomaly2"
SENTINEL_FILE = "models/uad.py"  # a file the Dinomaly2 model code cannot be imported without

# Owner budget cap for task #15 (issue #15, Constraints), counted against the $50 project cap.
JOB_CAP_USD = 1.00
# Upper bound on the job timeout implied by the cap: cap / price per second, in seconds.
MAX_TIMEOUT_S = int(JOB_CAP_USD / GPU_USD_PER_SECOND)
# The job needs about a minute once the image exists; 15 minutes is generous and below the bound.
JOB_TIMEOUT_S = min(900, MAX_TIMEOUT_S)

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass
class PinStatus:
    """Result of :func:`check_submodule`. ``ok`` iff ``problems`` is empty."""

    recorded: str | None = None  # gitlink commit in the superproject HEAD
    checked_out: str | None = None  # commit of the submodule working tree
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def parse_gitlink(ls_tree_output: str, path: str = SUBMODULE_PATH) -> str | None:
    """Commit hash from ``git ls-tree HEAD <path>`` output, or None if ``path`` is not a gitlink.

    A gitlink line is ``160000 commit <sha>\\t<path>``; a normal file or tree has another mode.
    """
    for line in ls_tree_output.splitlines():
        meta, _, name = line.partition("\t")
        parts = meta.split()
        if name == path and len(parts) == 3 and parts[0] == "160000" and parts[1] == "commit":
            return parts[2] if _SHA_RE.match(parts[2]) else None
    return None


def evaluate_pin(
    *,
    exists: bool,
    recorded: str | None,
    checked_out: str | None,
    dirty: bool,
) -> list[str]:
    """Pure decision rule behind :func:`check_submodule`; returns one message per problem."""
    fix = "run `git submodule update --init --recursive`"
    if not exists:
        return [f"{SUBMODULE_PATH}/ is missing or empty (the submodule is not checked out): {fix}."]
    problems = []
    if recorded is None:
        problems.append(
            f"{SUBMODULE_PATH} is not a pinned submodule: the superproject HEAD has no gitlink "
            f"for it. Add it with `git submodule add` and commit the gitlink."
        )
    if checked_out is None:
        problems.append(f"cannot read the commit checked out in {SUBMODULE_PATH}: {fix}.")
    if recorded and checked_out and recorded != checked_out:
        problems.append(
            f"{SUBMODULE_PATH} is not at the pinned commit: checked out {checked_out[:12]}, "
            f"recorded {recorded[:12]}. Run `git submodule update --init` to return to the pin, "
            f"or commit the new gitlink on purpose (and update the README/guide hash)."
        )
    if dirty:
        problems.append(
            f"{SUBMODULE_PATH} has local modifications; the upstream code must not be edited. "
            f"Discard them with `git -C {SUBMODULE_PATH} checkout -- .` and "
            f"`git -C {SUBMODULE_PATH} clean -fd`."
        )
    return problems


def _git(args: list[str], cwd: Path) -> str | None:
    """stdout of ``git <args>`` run in ``cwd``, or None when git fails or is not installed."""
    try:
        res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    return res.stdout if res.returncode == 0 else None


def check_submodule(repo_root: Path) -> PinStatus:
    """Check that the Dinomaly2 submodule under ``repo_root`` is present, pinned and unedited."""
    repo_root = Path(repo_root)
    sub = repo_root / SUBMODULE_PATH
    exists = (sub / SENTINEL_FILE).is_file()
    status = PinStatus()
    tree = _git(["ls-tree", "HEAD", SUBMODULE_PATH], repo_root)
    status.recorded = parse_gitlink(tree, SUBMODULE_PATH) if tree else None
    dirty = False
    if exists:
        head = _git(["rev-parse", "HEAD"], sub)
        status.checked_out = head.strip() if head else None
        porcelain = _git(["status", "--porcelain"], sub)
        dirty = bool(porcelain and porcelain.strip())
    status.problems = evaluate_pin(
        exists=exists, recorded=status.recorded, checked_out=status.checked_out, dirty=dirty
    )
    return status


def human_size(n_bytes: int) -> str:
    """``n_bytes`` as ``84.2 MiB`` style text (binary units, one decimal)."""
    size = float(n_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{n_bytes} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def download_complete(local_size: int, remote_size: int | None) -> bool | None:
    """True iff the local file has the size the server announced; None if the server gave none."""
    if remote_size is None:
        return None
    return local_size == remote_size


def render_weights_report(info: dict) -> str:
    """Markdown table for the weights record the GPU job returns (see the job for the keys)."""
    done = {True: "yes", False: "**NO**", None: "unknown (no Content-Length)"}[
        info["download_complete"]
    ]
    rows = [
        ("file name", info["file_name"]),
        ("size on Volume", f"{info['size_bytes']} B ({human_size(info['size_bytes'])})"),
        ("size announced by server", str(info["remote_size_bytes"])),
        ("download complete (sizes equal)", done),
        (
            "downloaded in this run",
            "yes" if info["downloaded_now"] else "no (cached on the Volume)",
        ),
        ("source URL", info["url"]),
        ("sha256", info["sha256"]),
        ("stored at", info["path"]),
        ("missing keys when loaded", str(info["missing_keys"])),
        ("unexpected keys when loaded", str(info["unexpected_keys"])),
    ]
    lines = ["| item | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


def cost_line(seconds: float, label: str) -> str:
    """One printable cost line, same wording as the task #14 job."""
    gpu_hours = seconds / 3600
    usd = seconds * GPU_USD_PER_SECOND
    return (
        f"cost estimate ({label}): {seconds:.1f} s = {gpu_hours:.5f} GPU-h = ${usd:.5f} "
        f"({GPU_NAME} at ${GPU_USD_PER_SECOND}/s; cap ${JOB_CAP_USD})"
    )
