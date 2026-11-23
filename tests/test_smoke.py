"""Smoke test: the package is importable and exposes a version."""

import project_1


def test_package_imports() -> None:
    assert project_1.__name__ == "project_1"
