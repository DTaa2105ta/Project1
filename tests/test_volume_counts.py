from project1.analysis.volume_counts import (
    GPU_USD_PER_SECOND,
    JOB_CAP_USD,
    JOB_TIMEOUT_S,
    compare_counts,
    count_tree,
    estimate_cost,
    render_table,
    sha256_file,
)


def _make(root, spec):
    for rel, n in spec.items():
        d = root / rel
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            (d / f"f{i}.jpg").write_bytes(b"x")


def test_count_tree_groups_by_subdir_and_skips_hidden(tmp_path):
    _make(tmp_path, {"Casting_class1/train/good": 3, "Casting_class1/test/defective": 2})
    (tmp_path / "Casting_class1/train/good/.hidden").write_bytes(b"x")
    (tmp_path / "Casting_class1/loose.txt").write_bytes(b"x")
    (tmp_path / "other").mkdir()
    (tmp_path / "other/ignored.jpg").write_bytes(b"x")
    got = count_tree(tmp_path)
    assert got["Casting_class1"] == {".": 1, "test/defective": 2, "train/good": 3}
    assert got["Casting_class2"] == {} and got["Casting_class3"] == {}


def test_compare_detects_missing_and_extra(tmp_path):
    local = {"Casting_class1": {"a": 3, "b": 1}, "Casting_class2": {"a": 2}}
    remote = {"Casting_class1": {"a": 3}, "Casting_class2": {"a": 2, "z": 1}}
    rows = {(r["class"], r["subdir"]): r for r in compare_counts(local, remote)}
    assert rows[("Casting_class1", "a")]["ok"]
    assert not rows[("Casting_class1", "b")]["ok"] and rows[("Casting_class1", "b")]["remote"] == 0
    assert not rows[("Casting_class2", "z")]["ok"] and rows[("Casting_class2", "z")]["local"] == 0


def test_render_table_totals_and_mismatch_marker():
    rows = compare_counts({"Casting_class1": {"a": 3}}, {"Casting_class1": {"a": 2}})
    text = render_table(rows)
    assert "| Casting_class1 | a | 3 | 2 | **NO** |" in text
    assert "| **total** | | 3 | 2 | **NO** |" in text


def test_sha256_file(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_estimate_cost_hand_computed():
    est = estimate_cost(3600, price_per_second=0.0002)
    assert est["gpu_hours"] == 1.0 and abs(est["usd"] - 0.72) < 1e-12


def test_job_timeout_cannot_exceed_issue_cap():
    assert JOB_TIMEOUT_S * GPU_USD_PER_SECOND <= JOB_CAP_USD
