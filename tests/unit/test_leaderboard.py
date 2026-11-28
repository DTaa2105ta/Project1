"""Leaderboard (Refs #24) and the p1 CLI: committed inputs, CPU only, nothing launched."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from project1 import cli
from project1.pipeline import leaderboard as lb

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    out = tmp_path_factory.mktemp("lb")
    import os

    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        doc, md, js = lb.write(out)
        first = (md.read_bytes(), js.read_bytes())
        lb.write(out)
        second = (md.read_bytes(), js.read_bytes())
    finally:
        os.chdir(cwd)
    return doc, first, second


def test_written_twice_byte_identical(written):
    _, first, second = written
    assert first == second


def test_no_ranking_words(written):
    _, (md, js), _ = written
    for text in (md.decode(), js.decode()):
        assert not re.search(r"\b(best|better|worse|winner|rank \d)\b", text, re.I)


def test_one_row_per_step_in_run_order_and_1022_not_run(written):
    doc = written[0]
    assert [r["stage"] for r in doc["rows"]] == ["R0-392", "R0-644", "K1", "K2 A0", "K2 A2m"]
    assert doc["not_run_resolutions"] == [1022]
    for r in doc["rows"]:
        assert set(r["i_auroc"]) == {"top_1pct", "top_0.1pct", "max"}


def test_removed_metrics_are_not_shown(written):
    _, (md, js), _ = written
    for text in (md.decode(), js.decode()):
        assert "AU-PRO@0.05" not in text and "FNR" not in text


def test_k2_flip_matches_the_compare_convention(written):
    doc = written[0]
    flip = next(
        p for p in doc["paired"]
        if p["a"] == "K2 A0" and p["metric"] == "AU-PRO@0.30"
    )  # fmt: skip
    k1 = next(r for r in doc["rows"] if r["stage"] == "K1")["AU-PRO@0.30"].sources[0][2]
    a0 = next(r for r in doc["rows"] if r["stage"] == "K2 A0")["AU-PRO@0.30"].sources[0][2]
    assert abs(flip["diff"].sources[0][2] - (a0 - k1)) < 1e-5


def test_every_shown_number_matches_its_source_value(written):
    doc = written[0]
    lines = lb.trace_lines(doc)
    assert len(lines) > 100
    for line in lines:
        shown, rest = line.split(" <- ", 1)
        raw = float(rest.rsplit(" = ", 1)[1])
        numbers = [float(x) for x in re.findall(r"-?\d+\.\d+", shown)]
        candidates = [round(raw, 4), round(raw, 3), round(raw, 2), round(raw * 1000, 1)]
        assert any(abs(n - c) < 1e-9 for n in numbers for c in candidates), line


def test_json_sources_are_relative_posix_paths(written):
    js = json.loads(written[1][1])
    files = re.findall(r'"file": "([^"]+)"', json.dumps(js))
    assert files and all(not Path(f).is_absolute() and "\\" not in f for f in files)


def test_mlflow_ui_prints_a_localhost_command(capsys):
    assert cli.main(["mlflow-ui", "--print-only"]) == 0
    out = capsys.readouterr().out
    assert "MLFLOW_ALLOW_FILE_STORE=true" in out and "--host 127.0.0.1" in out
    assert "mlflow==3.18.0" in out


def test_infer_without_dry_run_only_prints_the_command(capsys):
    assert cli.main(["infer", "--run-id", "baseline392-20261125T200809Z-l4-small"]) == 0
    assert "never launches" in capsys.readouterr().out


def test_passthrough_subcommands_reach_their_module(capsys):
    with pytest.raises(SystemExit):
        cli.main(["compare", "--help"])
    assert "--run-a" in capsys.readouterr().out
