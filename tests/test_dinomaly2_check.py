import shutil
import subprocess
from pathlib import Path

import pytest

from project1.analysis.dinomaly2_check import (
    JOB_CAP_USD,
    JOB_TIMEOUT_S,
    SENTINEL_FILE,
    SUBMODULE_PATH,
    check_submodule,
    cost_line,
    download_complete,
    evaluate_pin,
    human_size,
    parse_gitlink,
    render_weights_report,
)
from project1.analysis.volume_counts import GPU_USD_PER_SECOND

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA_A = "a" * 40
SHA_B = "b" * 40


def test_parse_gitlink_reads_commit_of_a_gitlink_line():
    line = f"160000 commit {SHA_A}\t{SUBMODULE_PATH}\n"
    assert parse_gitlink(line) == SHA_A


def test_parse_gitlink_rejects_normal_file_wrong_path_and_garbage():
    assert parse_gitlink(f"100644 blob {SHA_A}\t{SUBMODULE_PATH}\n") is None
    assert parse_gitlink(f"160000 commit {SHA_A}\tother/path\n") is None
    assert parse_gitlink("160000 commit nothex\t" + SUBMODULE_PATH) is None
    assert parse_gitlink("") is None


def test_evaluate_pin_ok():
    assert evaluate_pin(exists=True, recorded=SHA_A, checked_out=SHA_A, dirty=False) == []


def test_evaluate_pin_missing_gives_one_clear_message():
    msgs = evaluate_pin(exists=False, recorded=SHA_A, checked_out=None, dirty=False)
    assert len(msgs) == 1
    assert "missing" in msgs[0] and "git submodule update --init" in msgs[0]


def test_evaluate_pin_unpinned_commit_names_both_hashes():
    msgs = evaluate_pin(exists=True, recorded=SHA_A, checked_out=SHA_B, dirty=False)
    assert len(msgs) == 1
    assert "not at the pinned commit" in msgs[0]
    assert SHA_A[:12] in msgs[0] and SHA_B[:12] in msgs[0]


def test_evaluate_pin_no_gitlink_and_dirty_tree():
    msgs = evaluate_pin(exists=True, recorded=None, checked_out=SHA_A, dirty=True)
    assert any("not a pinned submodule" in m for m in msgs)
    assert any("local modifications" in m for m in msgs)


def test_human_size():
    assert human_size(512) == "512 B"
    assert human_size(88291785) == "84.2 MiB"
    assert human_size(3 * 1024**3) == "3.0 GiB"


def test_download_complete_three_states():
    assert download_complete(100, 100) is True
    assert download_complete(99, 100) is False
    assert download_complete(100, None) is None


def test_timeout_is_below_the_cap_bound():
    assert JOB_TIMEOUT_S * GPU_USD_PER_SECOND <= JOB_CAP_USD


def test_cost_line_hand_computed():
    # 3600 s = 1 GPU-hour = 3600 * 0.000164 = $0.5904
    line = cost_line(3600.0, "x")
    assert "1.00000 GPU-h" in line and "$0.59040" in line


def test_render_weights_report_marks_incomplete_download():
    info = {
        "file_name": "w.pth",
        "size_bytes": 10,
        "remote_size_bytes": 20,
        "download_complete": False,
        "downloaded_now": True,
        "url": "https://example.test/w.pth",
        "sha256": "0" * 64,
        "path": "/weights/w.pth",
        "missing_keys": [],
        "unexpected_keys": [],
    }
    text = render_weights_report(info)
    assert "w.pth" in text and "https://example.test/w.pth" in text and "**NO**" in text


# --- real git repositories in a temp dir (git is on every CI runner) -----------------------------

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(cwd, *args):
    subprocess.run(
        [
            "git",
            "-c",
            "protocol.file.allow=always",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def _make_repo_with_submodule(tmp_path):
    upstream = tmp_path / "upstream"
    (upstream / "models").mkdir(parents=True)
    (upstream / SENTINEL_FILE).write_text("# v1\n")
    _git(upstream, "init", "-q")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-q", "-m", "v1")
    root = tmp_path / "super"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "submodule", "add", "-q", str(upstream), SUBMODULE_PATH)
    _git(root, "commit", "-q", "-m", "add submodule")
    return root, root / SUBMODULE_PATH


@needs_git
def test_check_submodule_ok_then_dirty(tmp_path):
    root, sub = _make_repo_with_submodule(tmp_path)
    status = check_submodule(root)
    assert status.ok and status.recorded == status.checked_out and len(status.recorded) == 40
    (sub / SENTINEL_FILE).write_text("# edited\n")
    status = check_submodule(root)
    assert not status.ok and "local modifications" in status.problems[0]


@needs_git
def test_check_submodule_unpinned_after_new_commit_in_submodule(tmp_path):
    root, sub = _make_repo_with_submodule(tmp_path)
    (sub / "extra.py").write_text("x = 1\n")
    _git(sub, "add", ".")
    _git(sub, "commit", "-q", "-m", "v2")
    status = check_submodule(root)
    assert not status.ok
    assert any("not at the pinned commit" in p for p in status.problems)


@needs_git
def test_check_submodule_missing_directory(tmp_path):
    root, sub = _make_repo_with_submodule(tmp_path)
    shutil.rmtree(sub, onerror=lambda f, p, e: (Path(p).chmod(0o700), f(p)))
    status = check_submodule(root)
    assert not status.ok and "missing" in status.problems[0]


# --- the real repository: README and guide must carry the pinned commit --------------------------


def _real_gitlink() -> str | None:
    res = subprocess.run(
        ["git", "ls-tree", "HEAD", SUBMODULE_PATH], cwd=REPO_ROOT, capture_output=True, text=True
    )
    return parse_gitlink(res.stdout) if res.returncode == 0 else None


def test_readme_and_guide_record_the_pinned_commit():
    commit = _real_gitlink()
    if commit is None:
        pytest.skip("no gitlink for the submodule in this checkout")
    for doc in ("README.md", "docs/modal-guide.md"):
        assert commit in (REPO_ROOT / doc).read_text(encoding="utf8"), f"{doc} lacks {commit}"
