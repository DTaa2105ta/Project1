"""Tests for project1.split on a synthetic dataset (file names only; expectations by hand)."""

import json
from pathlib import Path

import pytest

from project1.core import split as sp

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "round0.yaml"
# (good, defective) per class; round-half-up of 60%: 12->7 (7.2), 5->3 (3.0), 10->6, 4->2 (2.4)
COUNTS = {"Casting_class1": (12, 19), "Casting_class2": (10, 5), "Casting_class3": (4, 7)}
# dev targets: good 12->7, 10->6, 4->2 ; defective 19->11 (11.4), 5->3, 7->4 (4.2)
TARGET_DEV = {
    ("Casting_class1", "good"): 7,
    ("Casting_class1", "defective"): 11,
    ("Casting_class2", "good"): 6,
    ("Casting_class2", "defective"): 3,
    ("Casting_class3", "good"): 2,
    ("Casting_class3", "defective"): 4,
}


def _dataset(root: Path) -> Path:
    for cls, (n_good, n_def) in COUNTS.items():
        for label, n in (("good", n_good), ("defective", n_def)):
            d = root / cls / "test" / label
            d.mkdir(parents=True)
            for i in range(n):
                (d / f"{label}_{i:02d}.jpg").write_bytes(b"")  # content is never read
        (root / cls / "train" / "good").mkdir(parents=True)
        (root / cls / "train" / "good" / "t0.jpg").write_bytes(b"")
    return root


def _groups_file(path: Path, groups: list[list[str]]) -> Path:
    doc = {"format_version": 1, "groups": [{"members": [{"id": i} for i in g]} for g in groups]}
    path.write_text(json.dumps(doc))
    return path


@pytest.fixture
def data(tmp_path):
    return _dataset(tmp_path / "data")


def _build(data, tmp_path, groups=None, config=CONFIG):
    gp = _groups_file(tmp_path / "groups.json", groups or [])
    return sp.build_split(data, config, gp)


def _sets(doc):
    return {r["id"]: r["set"] for rows in doc["images"].values() for r in rows}


def test_rounding_half_up():
    assert sp.n_dev_for(5, 0.6) == 3  # 3.0
    assert sp.n_dev_for(1, 0.5) == 1  # 0.5 -> 1
    assert sp.n_dev_for(91, 0.6) == 55  # 54.6
    assert sp.n_dev_for(69, 0.6) == 41  # 41.4
    assert sp.n_dev_for(0, 0.6) == 0


def test_strata_counts(data, tmp_path):
    doc = _build(data, tmp_path)
    assert len(doc["strata"]) == 6
    for r in doc["strata"]:
        key = (r["class"], r["label"])
        assert r["dev"] == TARGET_DEV[key] == r["target_dev"]
        assert r["dev"] + r["holdout"] == r["n"]
    assert doc["deviations"] == []
    # recount from the image list, not from the summary
    sets = _sets(doc)
    for (cls, label), tgt in TARGET_DEV.items():
        ids = [i for i in sets if i.startswith(f"{cls}/test/{label}/")]
        assert sum(sets[i] == "dev" for i in ids) == tgt


def test_no_overlap_full_coverage_no_train(data, tmp_path):
    doc = _build(data, tmp_path)
    listed = [r["id"] for rows in doc["images"].values() for r in rows]
    assert len(listed) == len(set(listed))  # each image once => in exactly one set
    on_disk = {p.relative_to(data).as_posix() for p in data.glob("*/test/*/*.jpg")}
    assert set(listed) == on_disk
    assert doc["n_images"] == len(on_disk) == sum(sum(v) for v in COUNTS.values())
    assert not any("/train/" in i for i in listed)
    assert {r["set"] for rows in doc["images"].values() for r in rows} == {"dev", "holdout"}
    for cls, rows in doc["images"].items():
        assert all(r["id"].startswith(cls + "/test/") for r in rows)
        assert all(r["id"].split("/")[2] == r["label"] for r in rows)


def test_same_seed_same_file_and_hash(data, tmp_path):
    a = _build(data, tmp_path)
    b = _build(data, tmp_path)
    assert sp.render(a) == sp.render(b)
    assert a["sha256"] == b["sha256"]
    out = tmp_path / "split.json"
    out.write_bytes(sp.render(a).encode())
    assert sp.verify_file(out) == a["sha256"]
    assert b"\r" not in out.read_bytes()


def test_hash_detects_tampering(data, tmp_path):
    doc = _build(data, tmp_path)
    doc["images"]["Casting_class1"][0]["set"] = (
        "holdout" if doc["images"]["Casting_class1"][0]["set"] == "dev" else "dev"
    )
    out = tmp_path / "split.json"
    out.write_text(sp.render(doc))
    with pytest.raises(ValueError, match="sha256"):
        sp.verify_file(out)


def test_different_seed_different_split(data, tmp_path):
    cfg2 = tmp_path / "c2.yaml"
    cfg2.write_text(CONFIG.read_text().replace("seed: 42", "seed: 43"))
    a = _build(data, tmp_path)
    b = _build(data, tmp_path, config=cfg2)
    assert a["seed"] == 42 and b["seed"] == 43
    assert _sets(a) != _sets(b)
    assert a["sha256"] != b["sha256"]
    assert a["config_sha256"] != b["config_sha256"]


def test_seed_and_config_hash_recorded(data, tmp_path):
    from project1.core.config import config_hash, load_config

    doc = _build(data, tmp_path)
    cfg = load_config(CONFIG)
    assert doc["seed"] == cfg.split.seed
    assert doc["ratio"] == {"dev": cfg.split.ratio.dev, "holdout": cfg.split.ratio.holdout}
    assert doc["config_sha256"] == config_hash(cfg)


def test_group_on_one_side(data, tmp_path):
    # A group within one stratum, and one spanning class1 good + class1 defective.
    g_one = [f"Casting_class1/test/good/good_{i:02d}.jpg" for i in (0, 1, 2)]
    g_span = [
        "Casting_class2/test/good/good_00.jpg",
        "Casting_class2/test/defective/defective_00.jpg",
        "Casting_class2/train/good/not_a_test_image.jpg",  # train members are ignored
    ]
    for seed in range(40, 60):  # many seeds: ungrouped, some would split the groups
        cfg = tmp_path / f"c{seed}.yaml"
        cfg.write_text(CONFIG.read_text().replace("seed: 42", f"seed: {seed}"))
        doc = _build(data, tmp_path, [g_one, g_span], config=cfg)
        s = _sets(doc)
        assert len({s[i] for i in g_one}) == 1
        assert len({s[i] for i in g_span[:2]}) == 1
        assert doc["group_list"]["n_groups_with_2plus_test_images"] == 2
        # strata still add up, deviations are reported when they happen
        for r in doc["strata"]:
            assert r["dev"] + r["holdout"] == r["n"]
            assert (r["dev"] != r["target_dev"]) == any(
                d.startswith(f"{r['class']}/{r['label']}:") for d in doc["deviations"]
            )


def test_group_without_deviation_is_balanced(data, tmp_path):
    # A group of 3 inside a stratum with room on both sides must keep the exact counts.
    g = [f"Casting_class1/test/defective/defective_{i:02d}.jpg" for i in (0, 1, 2)]
    doc = _build(data, tmp_path, [g])
    row = next(
        r for r in doc["strata"] if (r["class"], r["label"]) == ("Casting_class1", "defective")
    )
    assert row["dev"] == row["target_dev"] == 11


def test_group_larger_than_side_reports_deviation(data, tmp_path):
    # 4 test images of class3/good (target dev 2, holdout 2): a group of 3 must overshoot.
    g = [f"Casting_class3/test/good/good_{i:02d}.jpg" for i in (0, 1, 2)]
    doc = _build(data, tmp_path, [g])
    s = _sets(doc)
    assert len({s[i] for i in g}) == 1
    row = next(r for r in doc["strata"] if (r["class"], r["label"]) == ("Casting_class3", "good"))
    assert row["dev"] != row["target_dev"]
    assert any(d.startswith("Casting_class3/good:") for d in doc["deviations"])


def test_missing_group_file_fails_unless_flag(data, tmp_path):
    with pytest.raises(FileNotFoundError, match="group list not found"):
        sp.build_split(data, CONFIG, tmp_path / "nope.json")
    with pytest.raises(ValueError, match="no-group-list"):
        sp.build_split(data, CONFIG, None)
    doc = sp.build_split(data, CONFIG, None, no_group_list=True)
    assert doc["group_list"] == {
        "used": False,
        "sha256": None,
        "n_groups_with_2plus_test_images": 0,
    }


def test_cli_refuses_to_overwrite_different_split(data, tmp_path):
    out = tmp_path / "split.json"
    gp = _groups_file(tmp_path / "g.json", [])
    base = ["--data", str(data), "--config", str(CONFIG), "--groups", str(gp), "--out", str(out)]
    sp.main(base)
    first = out.read_bytes()
    sp.main(base)  # identical result: fine
    assert out.read_bytes() == first
    cfg2 = tmp_path / "c2.yaml"
    cfg2.write_text(CONFIG.read_text().replace("seed: 42", "seed: 7"))
    with pytest.raises(SystemExit, match="frozen"):
        sp.main(["--data", str(data), "--config", str(cfg2), *base[4:]])
    assert out.read_bytes() == first


def test_committed_split_is_valid():
    path = Path(__file__).resolve().parent.parent / "split.json"
    if not path.is_file():
        pytest.skip("split.json not generated yet")
    from project1.core.config import config_hash, load_config

    sp.verify_file(path)
    doc = json.loads(path.read_text())
    assert doc["seed"] == 42
    assert doc["config_sha256"] == config_hash(load_config(CONFIG))
