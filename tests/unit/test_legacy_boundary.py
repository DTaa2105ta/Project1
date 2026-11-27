"""Live code must not import ``project1.legacy`` (finished one-off smoke tests and checks)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "project1"
LEGACY_IMPORT = re.compile(r"^\s*(from|import)\s+project1\.legacy\b", re.MULTILINE)

# Live packages and the two live Modal jobs. The top-level shims (``project1/<name>.py``) and
# ``modal_jobs/legacy/`` may import legacy code: they exist only to keep old commands working.
LIVE = [
    *(SRC / pkg for pkg in ("core", "model", "pipeline", "ops", "analysis")),
    SRC / "cli.py",
    SRC / "demo.py",
    ROOT / "modal_jobs" / "train.py",
    ROOT / "modal_jobs" / "infer.py",
]


def _py_files(path: Path) -> list[Path]:
    return [path] if path.is_file() else sorted(path.rglob("*.py"))


def test_live_code_does_not_import_legacy():
    offenders = [
        str(f.relative_to(ROOT))
        for p in LIVE
        for f in _py_files(p)
        if LEGACY_IMPORT.search(f.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_live_paths_exist():
    assert all(p.exists() for p in LIVE)
