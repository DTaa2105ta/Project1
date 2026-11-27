"""Regression tier: every committed generated report equals a fresh regeneration, byte for byte.

CPU only, from committed inputs (result records, metric tables, compare JSON); no dataset file is
read. Regenerate a report with the command it names; never edit a report by hand.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from project1.analysis import baseline_report as br
from project1.analysis import smoke_highres_report as shr
from project1.analysis import smoke_report as sr
from project1.analysis import smoke_test as st
from project1.core.config import config_hash, load_config
from project1.core.data import load_split
from project1.pipeline import leaderboard as lb
from project1.pipeline import score_cell as sc

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(ROOT / "configs" / "round0.yaml")
RECORDED = (ROOT / "configs" / "round0.sha256").read_text(encoding="utf-8").strip()


def committed(path: str) -> str:
    # A Windows checkout with autocrlf may turn LF into CRLF; the committed bytes are LF.
    return (ROOT / path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def test_baseline_392_report():
    fresh = br.render_report(
        st.load_results(ROOT / "reports" / "baseline_392" / "results"),
        split_seed=CONFIG.split.seed,
        config_dump=CONFIG.model_dump(mode="json"),
        config_hash=config_hash(CONFIG),
        recorded_hash=RECORDED,
    )
    assert committed("reports/baseline_392/report.md") == fresh
    assert "\r" not in fresh
    assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[\/]", fresh)


def test_smoke_392_report():
    fresh = sr.render_report(
        st.load_results(ROOT / "reports" / "smoke_392" / "results"),
        resolutions=list(CONFIG.resolutions),
        recorded_config_sha256=RECORDED,
    )
    assert committed("reports/smoke_392/report.md") == fresh, sr.REGENERATE_COMMAND


def test_smoke_highres_report():
    fresh = shr.render_report(
        st.load_results(ROOT / "reports" / "smoke_highres" / "results"),
        st.load_results(ROOT / shr.BASELINE_RESULTS_DIR_TEXT),
        resolutions=list(CONFIG.resolutions),
    )
    assert committed("reports/smoke_highres/report.md") == fresh, shr.REGENERATE_COMMAND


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
