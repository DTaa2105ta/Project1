"""Git state of the project repository (moved verbatim from ``analysis.smoke_test``,
Refs #38)."""

from __future__ import annotations

from pathlib import Path


def git_state(repo_root: Path) -> tuple[str | None, bool | None]:
    """``(commit, dirty)`` of the project repository at ``repo_root``.

    ``commit`` is ``git rev-parse HEAD`` and ``dirty`` is True iff a tracked file differs from it
    (staged or unstaged, a modified submodule included; untracked files are not counted, so the
    results directory itself does not make the tree dirty). ``(None, None)`` when git is not
    available or ``repo_root`` is not a repository: the caller records that, never a guess.
    """
    import subprocess

    def run(args: list[str]) -> str | None:
        try:
            res = subprocess.run(
                ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
            )
        except OSError:
            return None
        return res.stdout if res.returncode == 0 else None

    head = run(["rev-parse", "HEAD"])
    status = run(["status", "--porcelain", "--untracked-files=no"])
    if head is None or status is None:
        return None, None
    return head.strip(), bool(status.strip())
