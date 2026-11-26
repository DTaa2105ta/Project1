from pathlib import Path

from PIL import Image

from project1.analysis.count_discrepancies import class_gap, count_rows


def _mk(p: Path, v: int = 10) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (4, 4), v).save(p)


def test_gap_and_counts(tmp_path: Path) -> None:
    base = tmp_path / "Casting_class3"
    for n in ("2022-02-15_13_33_54_137_3_3", "2022-02-15_13_38_59_312_3_2"):
        _mk(base / f"train/good/{n}.jpg")
    _mk(base / "DISthresh/good/2022-02-15_13_33_54_137_3_3.png")
    wo, meta = class_gap(tmp_path, "class3")
    assert [r["name"] for r in wo] == ["2022-02-15_13_38_59_312_3_2.jpg"]
    assert wo[0]["suffix"] == "_3_2"
    assert meta[0]["with_foreground"] == 1 and meta[0]["without_foreground"] == 1
    rows = [r for r in count_rows(tmp_path) if r["class"] == "class3"]
    assert {(r["kind"], r["count"]) for r in rows} == {("real", 2), ("foreground", 1)}


def test_main_when_no_gap(tmp_path: Path, monkeypatch) -> None:
    import sys

    from project1.analysis.count_discrepancies import main

    data = tmp_path / "d"
    for c in ("class1", "class2", "class3"):
        _mk(data / f"Casting_{c}/train/good/2022-02-15_13_33_54_137_3_3.jpg")
        _mk(data / f"Casting_{c}/DISthresh/good/2022-02-15_13_33_54_137_3_3.png")
    out = tmp_path / "o"
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(data), "--out", str(out)])
    main()
    first = (out / "report.md").read_text(encoding="utf-8")
    main()
    assert first == (out / "report.md").read_text(encoding="utf-8")
    assert "covers 1/1" in first
