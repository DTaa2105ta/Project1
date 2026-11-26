"""CPU tests of ``project1.compare``: equal to ``paired_bootstrap_diff`` for any worker count."""

from __future__ import annotations

import numpy as np
import pytest

from project1.core.metrics import au_pro, i_auroc
from project1.core.stats import paired_bootstrap_diff
from project1.pipeline.compare import (
    KIND_AU_PRO,
    KIND_FNR,
    KIND_I_AUROC,
    Side,
    Spec,
    evaluate,
    paired_diffs,
    verdict,
)


def _data(seed: int = 3):
    rng = np.random.default_rng(seed)
    labels = np.array([0] * 8 + [1] * 8)
    masks = np.zeros((16, 8, 8), dtype=np.uint8)
    masks[8:, 2:4, 2:4] = 1

    def side(shift: float) -> Side:
        maps = rng.random((16, 8, 8)).astype(np.float32) + shift * masks
        return Side({"max": maps.reshape(16, -1).max(axis=1)}, maps, masks)

    return labels, side(0.8), side(0.0)


SPECS = [
    Spec(KIND_I_AUROC, None, "max"),
    Spec(KIND_FNR, 0.25, "max"),
    Spec(KIND_AU_PRO, 0.30),
]


def test_matches_paired_bootstrap_diff():
    labels, a, b = _data()
    got = paired_diffs(SPECS, a, b, labels, seed=0, n_replicates=40, chunk=7)
    ref_auroc = paired_bootstrap_diff(
        lambda d, y: i_auroc(d, y),
        a.scores["max"],
        b.scores["max"],
        labels,
        n_replicates=40,
        seed=0,
    )
    ref_aupro = paired_bootstrap_diff(
        lambda d, _y: au_pro(d[0], d[1], 0.30),
        (a.maps, a.masks),
        (b.maps, b.masks),
        labels,
        n_replicates=40,
        seed=0,
    )
    assert got[SPECS[0]] == ref_auroc
    assert got[SPECS[2]] == ref_aupro


def test_workers_do_not_change_results():
    labels, a, b = _data(5)
    one = paired_diffs(SPECS, a, b, labels, seed=1, n_replicates=30, workers=1)
    two = paired_diffs(SPECS, a, b, labels, seed=1, n_replicates=30, workers=2, chunk=4)
    assert one == two


def test_estimates_are_the_full_data_values():
    labels, a, b = _data()
    got = paired_diffs(SPECS[:1], a, b, labels, seed=0, n_replicates=10)
    d = got[SPECS[0]]
    assert d.a.estimate == evaluate(SPECS[0], a, labels)
    assert d.diff.estimate == pytest.approx(d.a.estimate - d.b.estimate)


def test_verdict_direction():
    labels, a, b = _data()
    got = paired_diffs(SPECS, a, b, labels, seed=0, n_replicates=200)
    assert verdict(SPECS[0], got[SPECS[0]]) == "A better"  # A has the stronger defect signal
    assert (
        verdict(SPECS[0], paired_diffs(SPECS[:1], b, a, labels, seed=0, n_replicates=200)[SPECS[0]])
        == "A worse"
    )
    same = paired_diffs(SPECS[:1], a, a, labels, seed=0, n_replicates=50)[SPECS[0]]
    assert verdict(SPECS[0], same).startswith("no evidence")
