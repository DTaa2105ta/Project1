"""Import boundaries of live code (Refs #38).

* Live code must not import ``project1.legacy`` (removed; the rule keeps it from coming back).
* Live code must not import ``project1.analysis`` (data studies and their report generators): the
  helpers the jobs need (submodule pin check, file hash, cost) live in ``project1.ops``.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "project1"
LEGACY_IMPORT = re.compile(r"^\s*(from|import)\s+project1\.legacy\b", re.MULTILINE)
ANALYSIS_IMPORT = re.compile(r"^\s*(from|import)\s+project1\.analysis\b", re.MULTILINE)

# Live packages and the two live Modal jobs.
LIVE = [
    *(SRC / pkg for pkg in ("core", "model", "pipeline", "ops")),
    SRC / "cli.py",
    SRC / "demo.py",
    ROOT / "modal_jobs" / "train.py",
    ROOT / "modal_jobs" / "infer.py",
]


def _py_files(path: Path) -> list[Path]:
    return [path] if path.is_file() else sorted(path.rglob("*.py"))


def _offenders(pattern: re.Pattern[str], paths: list[Path]) -> list[str]:
    return [
        str(f.relative_to(ROOT))
        for p in paths
        for f in _py_files(p)
        if pattern.search(f.read_text(encoding="utf-8"))
    ]


def test_live_code_does_not_import_legacy():
    assert _offenders(LEGACY_IMPORT, [*LIVE, SRC / "analysis"]) == []


def test_live_code_does_not_import_analysis():
    assert _offenders(ANALYSIS_IMPORT, LIVE) == []


def test_live_paths_exist():
    assert all(p.exists() for p in LIVE)
