"""Regression tier: every committed generated report equals a fresh regeneration, byte for byte.

CPU only, from committed inputs (result records, metric tables, compare JSON); no dataset file is
read. Regenerate a report with the command it names; never edit a report by hand.
"""

from __future__ import annotations

import os
from pathlib import Path

from project1.core.config import load_config
from project1.core.data import load_split
from project1.pipeline import leaderboard as lb
from project1.pipeline import score_cell as sc

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(ROOT / "configs" / "round0.yaml")


def committed(path: str) -> str:
    # A Windows checkout with autocrlf may turn LF into CRLF; the committed bytes are LF.
    return (ROOT / path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def test_score_cell_report():
    split_hash = load_split(ROOT / "split.json")["sha256"]
    tables = sc.read_tables(ROOT / "reports" / "score_cell", CONFIG, split_hash)
    assert committed("reports/score_cell/report.md") == sc.render_report(tables, CONFIG)


def test_leaderboard(tmp_path):
    cwd = os.getcwd()
    os.chdir(ROOT)  # the leaderboard reads and prints repository-relative paths
    try:
        _, md, js = lb.write(tmp_path)
    finally:
        os.chdir(cwd)
    assert md.read_bytes() == (ROOT / "reports" / "leaderboard.md").read_bytes()
    assert js.read_bytes() == (ROOT / "reports" / "leaderboard.json").read_bytes()
