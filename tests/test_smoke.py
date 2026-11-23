"""Smoke test: the package is importable."""

import project1


def test_package_imports() -> None:
    assert project1.__name__ == "project1"
