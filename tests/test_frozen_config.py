"""Guard: the committed round-0 config must keep matching its recorded sha256 (task #4)."""

from pathlib import Path

from project1.core.config import config_hash, load_config

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "round0.yaml"
HASH_FILE = ROOT / "configs" / "round0.sha256"

FROZEN_MSG = (
    "The frozen round-0 config no longer matches configs/round0.sha256. Changing a frozen "
    "value after results exist requires a plan section 14 entry, and it must not be used to "
    "re-pick the chosen configuration."
)


def test_round0_hash_matches_recorded() -> None:
    recorded = HASH_FILE.read_text(encoding="utf-8").strip()
    assert config_hash(load_config(CONFIG)) == recorded, FROZEN_MSG


def test_hash_file_is_single_line() -> None:
    assert len(HASH_FILE.read_text(encoding="utf-8").splitlines()) == 1


def test_round0_values_are_explicit_and_as_frozen() -> None:
    cfg = load_config(CONFIG)
    assert cfg.resolutions == [392, 644, 1022]
    assert cfg.aggregations == ["top_1pct", "top_0.1pct", "max"]
    assert cfg.fpr_targets == [0.05]
    assert (cfg.split.ratio.dev, cfg.split.ratio.holdout, cfg.split.seed) == (0.6, 0.4, 42)
    assert cfg.selection.weights == [1.0] * 4
    assert cfg.recall_by_size.pixel_fpr_targets == [0.05, 0.01]


def test_hash_independent_of_line_endings(tmp_path: Path) -> None:
    raw = CONFIG.read_bytes().replace(b"\r\n", b"\n")
    recorded = HASH_FILE.read_text(encoding="utf-8").strip()
    for name, data in (("lf.yaml", raw), ("crlf.yaml", raw.replace(b"\n", b"\r\n"))):
        p = tmp_path / name
        p.write_bytes(data)
        assert config_hash(load_config(p)) == recorded, FROZEN_MSG


def test_changed_value_is_detected(tmp_path: Path) -> None:
    p = tmp_path / "changed.yaml"
    p.write_text(CONFIG.read_text(encoding="utf-8").replace("close_gap: 0.5", "close_gap: 0.4"))
    assert config_hash(load_config(p)) != HASH_FILE.read_text(encoding="utf-8").strip()
