"""Unit tests of the k2b selection rule (``project1.analysis.k2b_phase_c``), hand-set CIs."""

from __future__ import annotations

from project1.analysis.k2b_phase_c import choose_arm, parse_arm, selection_verdict

AGGS = ("top_1pct", "top_0.1pct", "max")


def ci(est, lo, hi):
    return {"estimate": est, "lower": lo, "upper": hi}


def diffs(target=None, **over):
    target = target or ci(0.05, 0.01, 0.09)
    d = {"AU-PRO@0.05": target, "AU-PRO@0.30": ci(0.0, -0.02, 0.02)}
    for a in AGGS:
        d[f"I-AUROC/{a}"] = ci(0.0, -0.05, 0.05)
        d[f"FNR/{a}"] = ci(0.0, -0.05, 0.05)
    d.update(over)
    return d


def test_pass_when_target_excludes_zero_and_no_regression():
    v = selection_verdict(diffs(), AGGS)
    assert v["evidence_of_improvement"] and v["material_regressions"] == []


def test_target_ci_touching_zero_does_not_pass():
    v = selection_verdict(diffs(target=ci(0.05, 0.0, 0.1)), AGGS)
    assert not v["target_ci_excludes_0_positive"] and not v["evidence_of_improvement"]


def test_regression_at_any_pooling_fails_the_arm():
    v = selection_verdict(diffs(**{"I-AUROC/max": ci(-0.1, -0.2, -0.01)}), AGGS)
    assert v["material_regressions"] == ["I-AUROC/max"] and not v["evidence_of_improvement"]
    v = selection_verdict(diffs(**{"FNR/top_1pct": ci(0.1, 0.01, 0.2)}), AGGS)
    assert v["material_regressions"] == ["FNR/top_1pct"]
    v = selection_verdict(diffs(**{"AU-PRO@0.30": ci(-0.05, -0.08, -0.001)}), AGGS)
    assert v["material_regressions"] == ["AU-PRO@0.30"]


def test_choose_arm_takes_the_larger_point_difference_or_none():
    a = selection_verdict(diffs(target=ci(0.03, 0.01, 0.05)), AGGS)
    b = selection_verdict(diffs(target=ci(0.06, 0.02, 0.10)), AGGS)
    fail = selection_verdict(diffs(target=ci(0.2, -0.01, 0.4)), AGGS)
    assert choose_arm({"A1m": a, "A2m": b}) == "A2m"
    assert choose_arm({"A2m": fail}) is None


def test_parse_arm():
    assert parse_arm("A2m=k2ba2m518-20261128T000000Z-h100-base:1") == (
        "A2m",
        "k2ba2m518-20261128T000000Z-h100-base",
        1,
    )


def test_present_keys_skips_empty_groups_only():
    from project1.analysis.k2b_phase_c import present_keys
    from project1.analysis.k2b_sweep import TYPE_DISC, GridRegion

    regions = [
        GridRegion(0, 1, TYPE_DISC, 11.3, 1, "<1"),
        GridRegion(1, 1, TYPE_DISC, 9.0, 1, "<1"),
    ]
    keys = present_keys(regions, 3)
    assert "all" in keys and "size:<1" in keys and "type:stamped disc" in keys
    assert "size:>=4" not in keys and "type:scratch-like" not in keys
