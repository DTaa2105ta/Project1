"""Import rules of the package layout (docs/architecture.md, "Layers").

Layers, lowest first; a package may import its own layer or a lower one, never a higher one::

    core      config, data, split, contracts, metrics, stats, aggregation   (numpy, pydantic)
    ops       MLflow tracking, cost, experiment files, git, submodule pin
    model     the Dinomaly2 adapter (the only torch code)
    pipeline  inference post-processing, scoring with CIs, paired comparison, leaderboard
    viz, kaizen2, analysis   pictures, kaizen-2 research code, one-off data studies
    cli.py, modal_jobs/      entry points: nothing imports them

``analysis`` (data studies) is imported by nobody. Heavy libraries stay where they belong:
``torch`` in ``model`` (and lazily in ``core.data`` for the torch Dataset), ``mlflow`` in
``ops.tracking``, ``modal`` in ``modal_jobs`` only.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "project1"
LAYER = {"core": 0, "ops": 1, "model": 2, "pipeline": 3, "viz": 4, "kaizen2": 4, "analysis": 4}
IMPORT = re.compile(r"^\s*(?:from|import)\s+project1\.(\w+)", re.MULTILINE)


def _imports(path: Path, pattern: re.Pattern[str] = IMPORT) -> set[str]:
    return set(pattern.findall(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("package", sorted(LAYER))
def test_package_imports_only_its_layer_or_lower(package):
    bad = []
    for f in sorted((SRC / package).rglob("*.py")):
        for target in _imports(f):
            unknown = target not in LAYER  # cli or a package that has no layer
            if unknown or (target != package and LAYER[target] >= LAYER[package]):
                bad.append(f"{f.relative_to(ROOT)} -> {target}")
    assert bad == []


def test_nobody_imports_analysis():
    files = [*SRC.rglob("*.py"), *(ROOT / "modal_jobs").glob("*.py")]
    bad = [
        str(f.relative_to(ROOT))
        for f in files
        if "analysis" in _imports(f) and SRC / "analysis" not in f.parents
    ]
    assert bad == []


@pytest.mark.parametrize(
    ("library", "allowed"),
    [
        ("torch", {"model/dinomaly2_adapter.py", "core/data.py"}),
        ("mlflow", {"ops/tracking.py"}),
        ("modal", set()),
    ],
)
def test_heavy_libraries_stay_in_their_place(library, allowed):
    pattern = re.compile(rf"^\s*(?:from|import)\s+{library}\b", re.MULTILINE)
    bad = [
        f.relative_to(SRC).as_posix()
        for f in sorted(SRC.rglob("*.py"))
        if pattern.search(f.read_text(encoding="utf-8"))
        and f.relative_to(SRC).as_posix() not in allowed
    ]
    assert bad == []
