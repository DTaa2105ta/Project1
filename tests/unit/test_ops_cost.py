"""Tests of the file hash and GPU cost helpers in ``project1.ops.cost`` (hand-computed values)."""

from project1.ops.cost import estimate_cost, sha256_file


def test_sha256_file(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_estimate_cost_hand_computed():
    est = estimate_cost(3600, price_per_second=0.0002)
    assert est["gpu_hours"] == 1.0 and abs(est["usd"] - 0.72) < 1e-12
