"""Tests for the generated smoke-test report (task #17).

Expected values are hand-computed from synthetic result dicts. Prices are patched to round numbers
(L4 0.001 USD/s, T4 0.0005 USD/s, no CPU or memory line) so every cost can be checked by hand.
"""

import re
from pathlib import Path

import pytest

from project1.analysis import smoke_report as sr
from project1.analysis import smoke_test as st
from project1.core.config import load_config
from project1.model.dinomaly2_adapter import DEVIATIONS
from project1.ops import cost

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "reports" / "smoke_392" / "results"
REPORT = ROOT / "reports" / "smoke_392" / "report.md"
SMALL = sr.ROUND0_BACKBONE  # a ViT-S/14 name
BIG = SMALL.replace("small", "base")
RES0 = 140  # 10 x 14: 100 patch tokens; synthetic, not a frozen value
RESOLUTIONS = [RES0, 280, 420]  # 100, 400, 900 tokens


@pytest.fixture(autouse=True)
def round_prices(monkeypatch):
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "L4", 0.001)
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "T4", 0.0005)
    monkeypatch.setattr(cost, "CPU_USD_PER_CORE_SECOND", 0.0)
    monkeypatch.setattr(cost, "MEM_USD_PER_GIB_SECOND", 0.0)


def run(
    gpu="L4",
    backbone=SMALL,
    step=0.5,
    alloc_mib=2048.0,
    trained=1000,
    seconds=100.0,
    wall=200.0,
    wait_mean=0.001,
    stamp="A",
    with_commit=True,
):
    mean_step = step
    out = {
        "ok": True,
        "problems": [],
        "run_id": f"smoke{RES0}-{stamp}-{gpu.lower()}-{backbone.split('_')[-2]}",
        "gpu": gpu,
        "backbone": backbone,
        "params": {"seed": 9, "steps": 4, "per_group": 2},
        "data": {
            "train_images": 8,
            "resolution": RES0,
            "dev_images_used": 12,
            "dev_images_total": 95,
            "dev_per_class_label": 2,
            "split_sha256": "s" * 64,
        },
        "train": {
            "steps": 4,
            "batch_size": 2,
            "losses": [0.9, 0.5, 0.3, 0.1],
            "loss_all_finite": True,
            "step_seconds": {"median": step, "p90": step, "mean": mean_step},
            "data_wait_seconds": {"median": 0.0, "mean": wait_mean, "p90": 0.01},
            "peak_alloc_mib": alloc_mib,
            "peak_reserved_mib": alloc_mib * 1.5,
            "n_trainable_params": trained,
            "n_encoder_params": 5000,
        },
        "model": {"trainable_params": trained},
        "inference": {
            "n_images": 12,
            "map_shapes_ok": True,
            "outputs_all_finite": True,
            "seconds_per_image": {"median": 0.02},
            "peak_alloc_mib": 512.0,
        },
        "versions": {
            "python": "3.99.1",
            "torch": "9.9.9",
            "torchvision": "8.8.8",
            "numpy": "7.7.7",
        },
        "gpu_total_mib": 20480.0,
        "config_sha256": "c" * 64,
        "split_file_sha256": "f" * 64,
        "submodule_commit": "d" * 40,
        "mlflow": "not logged: test",
        "holdout_log_exists": False,
        "seconds": seconds,
        "gpu_hours": seconds / 3600,
        "cost_usd_in_container": seconds * st.price_per_second(gpu),
        "wall_seconds": wall,
        "cost_usd_upper": wall * st.price_per_second(gpu),
        "timeout_seconds": 1000,
    }
    if with_commit:
        out["project_git_commit"] = "e" * 40
        out["project_git_dirty"] = False
    return out


def render(results, **kw):
    kw.setdefault("resolutions", RESOLUTIONS)
    return sr.render_report(results, **kw)


# --- pure computations --------------------------------------------------------------------------


def test_cost_per_step_is_seconds_times_price():
    assert sr.cost_per_step(0.5, "L4") == pytest.approx(0.0005)
    assert sr.cost_per_step(1.0, "T4") == pytest.approx(0.0005)


def test_tokens_per_image_and_non_multiple():
    assert sr.tokens_per_image(140, 14) == 100
    assert sr.tokens_per_image(14, 14) == 1
    with pytest.raises(ValueError):
        sr.tokens_per_image(150, 14)


def test_project_cost_is_linear_in_tokens():
    p = sr.project_cost(base_step_seconds=0.5, base_tokens=100, tokens=400, steps=10, gpu="L4")
    assert p["step_seconds"] == pytest.approx(2.0)  # 0.5 * 400 / 100
    assert p["seconds"] == pytest.approx(20.0)
    assert p["gpu_hours"] == pytest.approx(20 / 3600)
    assert p["usd"] == pytest.approx(0.02)  # 20 s * 0.001


def test_projection_table_hand_computed():
    proj = sr.projection_table(run(step=0.5), RESOLUTIONS)
    # tokens 100, 400, 900; usd = steps * 0.5 * tokens / 100 * 0.001
    assert [r["tokens"] for r in proj["rows"]] == [100, 400, 900]
    assert proj["smallest"][10000] == pytest.approx(5.0)
    assert proj["smallest"][40000] == pytest.approx(20.0)
    assert proj["others"][10000] == pytest.approx(20.0 + 45.0)
    assert proj["others"][40000] == pytest.approx(80.0 + 180.0)


def test_projection_sorts_resolutions():
    proj = sr.projection_table(run(step=0.5), [420, 140, 280])
    assert [r["resolution"] for r in proj["rows"]] == [140, 280, 420]


def test_spend_totals_use_unrounded_values_and_skip_unknown():
    a = run(seconds=3600.0, wall=7200.0)  # in-container 3.6 USD, upper 7.2 USD (L4 0.001/s)
    b = run(gpu="T4", seconds=1800.0, wall=1800.0, stamp="B")  # 0.9 and 0.9
    failed = {
        "ok": False,
        "seconds": None,
        "gpu_hours": None,
        "cost_usd_in_container": None,
        "cost_usd_upper": 0.3,
        "run_id": "f",
    }
    t = sr.spend_totals([a, b, failed])
    assert t["n_runs"] == 3 and t["n_ok"] == 2 and t["n_unknown"] == 1
    assert t["in_container_usd"] == pytest.approx(3.6 + 0.9)
    assert t["upper_usd"] == pytest.approx(7.2 + 0.9 + 0.3)
    assert t["gpu_hours"] == pytest.approx(1.0 + 0.5)
    assert t["share_of_cap"] == pytest.approx(8.4 / st.ISSUE_CAP_USD)


def test_latest_by_key_takes_the_last_run_and_skips_failures():
    old = run(stamp="A", step=1.0)
    new = run(stamp="B", step=2.0)
    bad = dict(run(stamp="C", step=3.0), ok=False)
    assert (
        sr.latest_by_key([old, new, bad])[("L4", SMALL)]["train"]["step_seconds"]["median"] == 2.0
    )


# --- conditional sentences flip with the data ---------------------------------------------------


def test_compare_gpus_sentence_flips_with_the_data():
    a = run(gpu="L4", step=0.5)  # 0.0005 USD/step
    b = run(gpu="T4", step=1.0)  # 0.0005 USD/step
    s = sr.compare_gpus(a, b)
    assert "L4 is faster than T4" in s and "2.00x" in s
    assert "as expensive per step" in s
    b2 = run(gpu="T4", step=0.9)  # 0.00045 USD/step: T4 now cheaper per step, still slower
    s2 = sr.compare_gpus(a, b2)
    assert "L4 is faster than T4" in s2 and "more expensive per step" in s2
    b3 = run(gpu="T4", step=0.4)  # T4 now faster too
    assert "L4 is slower than T4" in sr.compare_gpus(a, b3)


def test_compare_backbones_ratios_hand_computed():
    small = run(step=1.0, alloc_mib=1000.0, trained=10)
    big = run(backbone=BIG, step=2.5, alloc_mib=2000.0, trained=40)
    s = sr.compare_backbones(small, big)
    assert "2.50x the step time" in s and "2.00x the peak allocated VRAM" in s
    assert "4.00x the trained parameters" in s


def test_verdict_flips_at_the_cap():
    assert "within" in sr._verdict(5.0, 6.0) and "margin $1.00" in sr._verdict(5.0, 6.0)
    assert "within" in sr._verdict(6.0, 6.0)
    assert "EXCEEDS" in sr._verdict(5.0, 4.0) and "by $1.00" in sr._verdict(5.0, 4.0)


def test_projection_section_flips_with_the_caps(monkeypatch):
    results = [run(step=0.5)]
    # 10000 steps: smallest 5.0 USD, others 65.0 USD
    monkeypatch.setattr(sr, "CAP_SMALLEST_USD", 6.0)
    monkeypatch.setattr(sr, "CAP_OTHERS_USD", 100.0)
    ok_text = "\n".join(sr._section_projection(results, RESOLUTIONS))
    assert "both caps hold" in ok_text and "at least one cap is exceeded" not in ok_text
    monkeypatch.setattr(sr, "CAP_OTHERS_USD", 60.0)
    bad_text = "\n".join(sr._section_projection(results, RESOLUTIONS))
    assert "at least one cap is exceeded" in bad_text and "stop and revisit" in bad_text
    assert "$65.00 **EXCEEDS** the $60.00 cap (by $5.00)" in bad_text


def test_projection_not_generated_without_the_base_run():
    text = "\n".join(sr._section_projection([run(gpu="T4")], RESOLUTIONS))
    assert "Not generated" in text
    assert sr.plan_rows([run(gpu="T4")], RESOLUTIONS) is None


def test_data_limited_label_flips_with_the_wait_share():
    gpu_bound = "\n".join(sr._section_measurements([run(step=1.0, wait_mean=0.01)]))
    limited = "\n".join(sr._section_measurements([run(step=1.0, wait_mean=0.5)]))
    assert "1.0% (GPU-bound)" in gpu_bound
    assert "50.0% (data-limited)" in limited


def test_git_commit_limitation_is_conditional():
    without = "\n".join(sr._section_limitations([run(with_commit=False)]))
    assert "project git commit is not recorded" in without and "not guessed" in without
    with_commit = "\n".join(sr._section_limitations([run(with_commit=True)]))
    assert "project git commit is not recorded" not in with_commit
    dirty = dict(run(), project_git_dirty=True)
    assert "dirty" in "\n".join(sr._section_limitations([dirty]))


def test_failed_run_is_listed_and_does_not_break_the_report():
    failed = {
        "ok": False,
        "run_id": "smoke140-Z-l4-small",
        "gpu": "L4",
        "backbone": SMALL,
        "problems": ["FunctionTimeoutError: 1000 s"],
        "seconds": None,
        "gpu_hours": None,
        "cost_usd_in_container": None,
        "wall_seconds": 1000.0,
        "cost_usd_upper": 1.0,
        "timeout_seconds": 1000,
    }
    text = render([run(), failed])
    assert "1 of 2 runs completed ok" in text
    assert "`smoke140-Z-l4-small`: FunctionTimeoutError: 1000 s" in text
    assert "not counting 1 run(s) with no in-container time" in text
    only_failed = render([failed])
    assert "No successful run" in only_failed


# --- numbers in the whole report ---------------------------------------------------------------


def test_report_numbers_hand_computed():
    a = run(seconds=3600.0, wall=7200.0, alloc_mib=2048.0)
    text = render([a])
    assert "| Epochs (steps x batch / training images) | 1.00 |" in text  # 4 * 2 / 8
    assert "| Patch tokens per image | 100 |" in text
    assert "| 20.00 | 2.00 (10.0%) |" in text  # 20480 MiB = 20 GiB; 2048 MiB = 2 GiB = 10%
    assert "$3.6000 in-container, $7.2000 upper bound, 1.0000 GPU-h" in text
    assert "240.0% of the $3.00 cap" in text and "**OVER THE CAP**" in text  # 7.2 / 3.0
    assert "| 0.0027 |" in text  # loose-loss share at the last step: min(0.9 * 3 / 1000, 0.9)


def test_spend_sentence_flips_when_the_total_is_within_the_cap():
    text = render([run(seconds=10.0, wall=30.0)])  # upper bound 0.03 USD
    assert "1.0% of the $3.00 cap" in text and "(within the cap)" in text
    assert "OVER THE CAP" not in text


def test_report_embeds_the_table_command_output_unedited():
    results = [run(), run(gpu="T4", stamp="B")]
    text = render(results)
    assert st.render_results_table(sorted(results, key=lambda r: r["run_id"])) in text


def test_report_renders_the_adapter_deviations_as_the_only_list():
    text = render([run()])
    for i, d in enumerate(DEVIATIONS, start=1):
        assert f"| {i} | {d.topic} | {d.upstream} | {d.this_run} |" in text
    assert "resize_mask=256" in text and "BEFORE" in text  # the row QA found missing
    assert "exactly as in `evaluation_batch`" not in text  # the claim QA found wrong


def test_report_states_the_lr_schedule_as_constant_after_warmup():
    text = render([run()])
    assert "whatever the total number of steps" in text
    assert "keeps it constant after the warm-up" in text


def test_report_uses_gib_not_mib():
    text = render([run(alloc_mib=4096.0)])
    assert "MiB" not in text  # no MiB unit anywhere in the prose or tables
    assert "4.00 / 6.00" in text  # alloc 4096 MiB, reserved 6144 MiB


def test_report_prints_parameters_with_sources():
    text = render([run()])
    assert st.PRICE_SOURCE in text
    assert f"| Round-0 training length (steps) | {sr.ROUND0_STEPS} | owner decision D2" in text
    assert "ledger in issue #55" in text


def test_config_hash_check_sentence_flips():
    r = [run()]
    assert "equals the content" in render(r, recorded_config_sha256="c" * 64)
    assert "differs from" in render(r, recorded_config_sha256="0" * 64)
    assert "not checked" in render(r)


# --- plan rows (Vietnamese) --------------------------------------------------------------------


def test_plan_rows_numbers_and_format():
    results = [
        run(step=0.5, alloc_mib=2048.0),
        run(backbone=BIG, step=1.25, alloc_mib=4096.0),
        run(gpu="T4", step=1.0, stamp="B"),
    ]
    o4, d1, d2, d3 = sr.plan_rows(results, RESOLUTIONS)
    assert o4.startswith("| **O4** | Backbone cho vòng 0 |") and o4.endswith("(mục 14) |")
    assert o4.count("|") == 5  # 4 columns
    for row in (d1, d2, d3):
        assert row.startswith(f"| {sr.DECISION_DATE} |")
        assert row.count("|") == 4  # 3 columns
    assert "0,500 s/bước, 2,00 GiB" in o4 and "1,250 s/bước, 4,00 GiB" in o4
    assert "5,00 USD ở 10000 bước (20,00 USD ở 40000 bước)" in d2  # smallest resolution
    assert "65,00 USD ở 10000 bước (260,00 USD ở 40000 bước)" in d2  # the others together
    assert "dừng và xem lại trước khi thấy bất kỳ điểm dev nào" in d2
    assert "L4 0,500 s/bước, 0,000500 USD/bước; T4 1,000 s/bước, 0,000500 USD/bước" in d3


def test_plan_rows_without_a_second_gpu_still_work():
    rows = sr.plan_rows([run()], RESOLUTIONS)
    assert rows is not None and "T4" not in rows[3]


# --- determinism and the committed report -----------------------------------------------------


def test_render_is_byte_identical_across_runs_and_input_order():
    results = [run(), run(gpu="T4", stamp="B"), run(backbone=BIG, stamp="C")]
    first = render(results)
    assert render(results) == first
    assert render(list(reversed(results))) == first


def test_report_has_no_cr_no_absolute_path_no_timestamp():
    text = render([run()])
    assert "\r" not in text and text.endswith("\n") and not text.endswith("\n\n")
    assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text)  # a drive path, not "https://"
    assert "/home/" not in text and "/Users/" not in text and "/tmp/" not in text
    assert not re.search(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", text)  # no date + clock time


def test_main_writes_the_same_bytes_twice_and_prints_the_plan_rows(tmp_path, capfd):
    cfg = load_config(ROOT / "configs" / "round0.yaml")
    res0 = min(cfg.resolutions)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    for r in [run(), run(gpu="T4", stamp="B")]:
        r["data"]["resolution"] = res0
        st.write_result(results_dir, r)
    out = tmp_path / "out" / "report.md"
    assert sr.main([str(results_dir), str(out)]) == 0
    first_bytes = out.read_bytes()
    first_stdout = capfd.readouterr().out
    assert sr.main([str(results_dir), str(out)]) == 0
    assert out.read_bytes() == first_bytes
    assert capfd.readouterr().out == first_stdout
    assert b"\r" not in first_bytes
    assert "| **O4** |" in first_stdout


def test_main_usage_and_empty_directory(tmp_path, capsys):
    assert sr.main([]) == 2
    (tmp_path / "empty").mkdir()
    assert sr.main([str(tmp_path / "empty"), str(tmp_path / "r.md")]) == 1
    assert "no result files" in capsys.readouterr().err


def test_committed_report_equals_a_fresh_regeneration(monkeypatch):
    monkeypatch.undo()  # the real prices, as in the committed report
    cfg = load_config(ROOT / "configs" / "round0.yaml")
    recorded = (ROOT / "configs" / "round0.sha256").read_text(encoding="utf-8").strip()
    fresh = sr.render_report(
        st.load_results(RESULTS_DIR),
        resolutions=list(cfg.resolutions),
        recorded_config_sha256=recorded,
    )
    # A Windows checkout with autocrlf may turn LF into CRLF; the committed bytes are LF.
    committed = REPORT.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    assert committed == fresh, f"regenerate with: {sr.REGENERATE_COMMAND}"


def test_committed_report_is_free_of_hand_typed_unit_errors():
    # QA/owner findings: MiB figures and the old typed numbers must not come back.
    committed = REPORT.read_bytes().decode("utf-8")
    assert "22.6 GiB" not in committed and "$0.434" not in committed
