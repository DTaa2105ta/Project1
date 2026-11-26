"""Tests for project1.duplicates on a tiny synthetic dataset (hand-computed expectations)."""

import json

import numpy as np
from PIL import Image

from project1.analysis import duplicates as dp


def _save(path, arr, fmt=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format=fmt)


def _img(seed):
    return np.random.default_rng(seed).integers(0, 255, (64, 64))


def _dataset(tmp_path):
    c = tmp_path / "Casting_class1"
    a, b = _img(1), _img(2)
    _save(c / "train/good/a.png", a)
    _save(c / "train/good/b.png", b)
    _save(c / "test/good/a_copy.png", a)  # exact copy of train a (same bytes)
    _save(c / "test/defective/b_bright.png", np.clip(b + 1, 0, 255))  # distance 1.0 == threshold
    _save(c / "test/defective/other.png", _img(3))
    (c / "test/good").mkdir(parents=True, exist_ok=True)
    (c / "test/good/broken.png").write_bytes(b"not an image")
    return tmp_path


def test_groups_pairs_and_leakage(tmp_path):
    res = dp.analyze(_dataset(tmp_path))
    assert [b["id"] for b in res["unreadable"]] == ["Casting_class1/test/good/broken.png"]
    assert len(res["exact"]) == 1
    g = {x["group_id"]: x for x in res["groups"]}
    assert len(g) == 2
    types = sorted(x["type"] for x in g.values())
    assert types == ["exact", "near"]
    assert res["pairs"]["train-test"] == {"class1": 2}
    assert res["pairs"]["test-test"] == {}
    lk = res["leakage"]
    assert lk["class1/test_good"]["with_train_dup"] == 1
    assert lk["class1/test_defective"]["with_train_dup"] == 1


def test_threshold_is_inclusive_and_empty_file_written(tmp_path):
    res = dp.analyze(_dataset(tmp_path), threshold=-1.0)
    assert res["groups"] == [] and res["exact"] != []  # exact still reported via sha256
    assert dp.groups_payload(res)["groups"] == []


def test_transitive_grouping_and_determinism(tmp_path):
    root = _dataset(tmp_path)
    r1 = json.dumps(dp.groups_payload(dp.analyze(root)), sort_keys=True)
    r2 = json.dumps(dp.groups_payload(dp.analyze(root)), sort_keys=True)
    assert r1 == r2
    members = [m["id"] for g in json.loads(r1)["groups"] for m in g["members"]]
    assert "Casting_class1/test/defective/other.png" not in members  # singletons absent


def test_distance_hand_computed():
    recs = [
        {"thumb": np.zeros(4, np.uint8)},
        {"thumb": np.array([0, 0, 4, 4], np.uint8)},
    ]
    d = dp.distance_matrix(recs)
    assert d[0, 1] == 2.0 and np.isinf(d[0, 0])


# ---- calibration, hash options, report derivability --------------------------------------

BRIGHT1 = dp.Mod("bright1", "brightness +1", "brightness", 1, True)
BIG = dp.Mod("bright100", "brightness +100", "brightness", 100, False)


def _params(**kw):
    base = {"cal_every": 1, "mods": (BRIGHT1, BIG)}
    return dp.Params(**{**base, **kw})


def _run(root, params):
    res = dp.analyze(root, params=params)
    return res, dp.render_report(res, [])


def test_calibration_hand_computed(tmp_path):
    res = dp.analyze(_dataset(tmp_path), params=_params())
    cal = res["calibration"]
    assert cal["n_sampled"] == 5  # every image (cal_every=1), broken.png excluded
    r1, r2 = cal["rows"]
    # +1 on values <= 254 never clips: thumbnail distance is exactly 1.0 == threshold (inclusive)
    assert (r1["median"], r1["p95"], r1["max"]) == (1.0, 1.0, 1.0)
    assert r1["caught"] == 5 and r1["n"] == 5
    assert r2["median"] > 1.0 and r2["caught"] == 0
    assert res["copy_recall"]["thumb"] == 100.0 and res["copy_recall"]["n"] == 5


def test_calibration_sampling_rule_and_noise_seed(tmp_path):
    root = _dataset(tmp_path)
    noise = dp.Mod("noise3", "noise", "noise", 3, True)
    p = dp.Params(cal_every=2, cal_offset=1, mods=(noise,))
    r1 = dp.analyze(root, params=p)["calibration"]
    r2 = dp.analyze(root, params=p)["calibration"]
    assert r1 == r2
    assert r1["n_sampled"] == 2  # sorted ids at positions 1 and 3 of 5
    r3 = dp.analyze(root, params=dp.Params(cal_every=2, cal_offset=1, cal_seed=1, mods=(noise,)))
    assert r3["calibration"]["rows"][0]["median"] != r1["rows"][0]["median"]


def test_hash_collisions_match_brute_force_and_test_test_distance(tmp_path):
    res = dp.analyze(_dataset(tmp_path), params=_params())
    recs = res["recs"]
    for o in res["params"].hash_options:
        name = dp.opt_name(o)
        exp = sum(
            any(
                str(r["hashes"][name]) == str(s["hashes"][name]) and r["sha256"] != s["sha256"]
                for s in recs
            )
            for r in recs
        )
        assert res["hash_collisions"][name] == exp
    test = [r for r in recs if r["split"] != "train"]
    exp_tt = min(
        np.abs(a["thumb"].astype(float) - b["thumb"]).mean()
        for i, a in enumerate(test)
        for b in test[i + 1 :]
    )
    assert res["nn_test_test_min"] == exp_tt


def test_hash_verdict_rules():
    p = dp.Params(hash_options=(("phash", 8), ("dhash", 8)))
    n = 200
    res = {
        "params": p,
        "recs": [None] * n,
        "hash_collisions": {"phash8x8": 3, "dhash8x8": 2},  # 1.5% > 1% limit, 1.0% not above
        "copy_recall": {
            "hash_small": {"phash8x8": 100.0, "dhash8x8": 89.0},  # min 90%
        },
    }
    v = dp.hash_verdicts(res)
    assert v["phash8x8"]["used"] == "diagnostic only"
    assert v["phash8x8"]["why"].startswith("not discriminative: 3 of 200 images (1.5%)")
    assert v["dhash8x8"]["why"].startswith("not robust to copies: 2 of 200 images (1.0%)")
    res["hash_collisions"] = {"phash8x8": 2, "dhash8x8": 2}
    res["copy_recall"]["hash_small"]["dhash8x8"] = 90.0
    v = dp.hash_verdicts(res)
    assert all(x["why"].startswith("passes both rules") for x in v.values())


def test_report_numbers_come_from_res(tmp_path):
    root = _dataset(tmp_path)
    res, text = _run(root, _params())
    assert "| brightness +1 | yes | 1.000 | 1.000 | 1.000 | 5/5 | caught |" in text
    assert "| brightness +100 | no |" in text and "0/5 | not caught |" in text
    assert "## Parameters" in text and "every 1th image by sorted id" in text
    assert f"{res['nn_test_test_min']:.2f}" in text and "Closest test -> other test" in text
    assert "Closest test -> train distance" in text
    for o in res["params"].hash_options:
        assert dp.opt_name(o) in text
    # mutate computed values: the report must follow, with no literal leftovers
    res["calibration"]["rows"][0].update(median=7.777, p95=8.888, max=9.999, caught=0)
    res["nn_test_test_min"] = 4.321
    res["copy_recall"]["thumb"] = 12.5
    out = dp.render_report(res, [])
    assert "7.777 | 8.888 | 9.999 | 0/5 | not caught" in out and "4.32" in out
    assert "12.5% of simulated copies" in out and "NOT MET" in out
    assert "1.000 | 1.000 | 1.000" not in out


def test_no_duplicates_branch_is_conditional(tmp_path):
    c = tmp_path / "Casting_class1"
    _save(c / "train/good/a.png", _img(1))
    _save(c / "test/good/b.png", _img(2))
    res, text = _run(tmp_path, _params())
    assert res["groups"] == []
    assert "**No duplicates found**" in text
    _, text2 = _run(_dataset(tmp_path / "x"), _params())
    assert "**No duplicates found**" not in text2


def test_main_is_byte_deterministic(tmp_path):
    root = _dataset(tmp_path / "data")
    outs = []
    for k in (1, 2):
        out = tmp_path / f"out{k}"
        dp.main(["--data", str(root), "--out", str(out)])
        outs.append(out)
    for name in ("near_duplicate_groups.json", "report.md"):
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes()
    text = (outs[0] / "report.md").read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    payload = json.loads((outs[0] / "near_duplicate_groups.json").read_text(encoding="utf-8"))
    assert set(payload) == {
        "format_version",
        "id_root",
        "distance",
        "near_threshold",
        "n_images",
        "n_unreadable",
        "groups",
    }
