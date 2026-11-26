"""Test tiers: the marker of every test comes from its folder (Refs #38).

``tests/unit`` -> ``unit``, ``tests/integration`` -> ``integration``, ``tests/regression`` ->
``regression`` (committed reports equal a fresh regeneration, byte for byte). A test outside these
folders is an error, so no test escapes the tiers. Run one tier with ``uv run pytest -m <tier>``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

TIERS = ("unit", "integration", "regression")
TESTS = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    for item in items:
        parts = Path(item.path).resolve().relative_to(TESTS).parts
        tier = parts[0] if len(parts) > 1 else None
        if tier not in TIERS:
            raise pytest.UsageError(
                f"{item.nodeid}: a test must live in tests/{{{','.join(TIERS)}}}"
            )
        item.add_marker(getattr(pytest.mark, tier))
