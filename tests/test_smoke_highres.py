"""Tests for the torch-free helpers of the larger-resolution smoke tests (task #18).

Prices are patched to round numbers (L4 0.001 USD/s, L40S 0.002 USD/s, no CPU or memory line) so
the timeouts (1000 s and 500 s, both a $1.00 worst case) and every sum can be checked by hand.
The synthetic resolutions (140, 280, 420) are test-only fixtures, not frozen values.
"""

import math
from types import SimpleNamespace

import pytest

from project1.analysis import smoke_highres as hr
from project1.analysis import smoke_test as st
from project1.core.data import PATCH
from project1.ops import cost

RESOLUTIONS = [140, 280, 420]  # 100, 400, 900 patch tokens at patch size 14
J1, J2, J3, J4 = (280, "L4"), (420, "L4"), (280, "L40S"), (420, "L40S")


@pytest.fixture
def round_prices(monkeypatch):
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "L4", 0.001)
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "L40S", 0.002)
    monkeypatch.setattr(cost, "CPU_USD_PER_CORE_SECOND", 0.0)
    monkeypatch.setattr(cost, "MEM_USD_PER_GIB_SECOND", 0.0)


def record(kind="ok", job=J1, stamp="A", cost=0.5):
    """A synthetic result record of the given kind (test-only fixture)."""
    res, gpu = job
    tokens = (res // PATCH) ** 2
    out = {
        "run_id": f"smoke{res}-{stamp}-{gpu.lower()}-small",
        "gpu": gpu,
        "params": {"resolution": res, "seed": 9, "steps": 300, "attempt": 1},
        "data": {"resolution": res},
        "ok": True,
        "problems": [],
        "seconds": 100.0,
        "cost_usd_upper": cost,
        "train": {"loss_all_finite": True, "batch_size": 16},
        "inference": {"outputs_all_finite": True, "map_shapes_ok": True},
        "positions": {"encoder_token_count": tokens, "has_interpolate_pos_encoding": True},
        "holdout_log_exists": False,
    }
    if kind == "ok":
        return out
    out["ok"] = False
    if kind == "timeout":
        out.update(seconds=None, problems=["FunctionTimeoutError: took too long"])
        for key in ("train", "inference", "positions", "holdout_log_exists"):
            del out[key]
    elif kind == "oom":
        out["problems"] = ["CUDA out of memory during training: boom"]
        out["train_oom"] = {"peak_alloc_mib": 1.0, "peak_reserved_mib": 2.0}
        del out["train"], out["inference"], out["holdout_log_exists"]
    elif kind == "oom_text":  # no train_oom field: found by the problem text only
        out["problems"] = ["CUDA out of memory. Tried to allocate 1 GiB"]
        del out["train"], out["inference"]
    elif kind == "oom_exception":  # an exception outside train_steps (e.g. the position check)
        out["problems"] = ["OutOfMemoryError: CUDA out of memory"]
        del out["train"], out["inference"]
    elif kind == "nonfinite_train":
        out["train"]["loss_all_finite"] = False
        out["problems"] = ["non-finite loss at step 3"]
        del out["inference"]
    elif kind == "nonfinite_inference":
        out["inference"]["outputs_all_finite"] = False
        out["problems"] = ["inference produced NaN/Inf"]
    elif kind == "wrong_shape":
        out["inference"]["map_shapes_ok"] = False
        out["problems"] = ["anomaly map has an unexpected shape"]
    elif kind == "wrong_tokens":
        out["positions"]["encoder_token_count"] = tokens + 1
        out["problems"] = ["encoder produced the wrong number of tokens"]
    elif kind == "error":
        out["problems"] = ["RuntimeError: a bug of ours"]
        for key in ("train", "inference", "positions", "holdout_log_exists"):
            del out[key]
    elif kind == "holdout":
        out["ok"] = True
        out["holdout_log_exists"] = True
    else:
        raise AssertionError(kind)
    return out


def check(job=J1, *, seed=9, results=(), resolutions=RESOLUTIONS, **kw):
    return hr.launch_check(
        resolution=job[0],
        gpu=job[1],
        seed=seed,
        results=list(results),
        resolutions=resolutions,
        **kw,
    )


# --- parameters ---------------------------------------------------------------------------------


def test_parameters_are_the_pinned_values():
    assert hr.ISSUE_CAP_USD == 4.00 and hr.JOB_BUDGET_USD == 1.00
    assert hr.ISSUE_CAP_USD != st.ISSUE_CAP_USD  # not #17's $3.00
    assert hr.GPUS == ("L4", "L40S")
    assert (hr.STEPS, hr.SEED, hr.PER_GROUP, hr.NUM_WORKERS, hr.MAX_ATTEMPTS) == (300, 9, 2, 4, 2)
    assert hr.OUTCOMES == ("ok", "oom", "timeout", "nonfinite", "wrong_output", "error")
    assert hr.REFUSALS == (
        "not_a_job",
        "earlier_job_missing",
        "already_done",
        "rerun_used",
        "over_cap",
        "wrong_seed",
    )


def test_backbone_is_a_known_backbone():
    from project1.model.dinomaly2_adapter import BACKBONE_SPECS

    assert hr.BACKBONE in BACKBONE_SPECS


def test_jobs_are_the_larger_resolutions_per_gpu_in_order():
    assert hr.jobs(RESOLUTIONS) == [J1, J2, J3, J4]
    assert hr.jobs([420, 140, 280]) == [J1, J2, J3, J4]  # ascending, whatever the input order
    assert hr.jobs([140]) == [] and hr.jobs([]) == []
    assert hr.jobs([140, 280, 280]) == [(280, "L4"), (280, "L40S")]


def test_job_timeout_is_floor_of_budget_over_price(round_prices):
    assert hr.job_timeout("L4") == 1000  # floor(1.00 / 0.001)
    assert hr.job_timeout("L40S") == 500  # floor(1.00 / 0.002)
    assert hr.worst_case_usd("L4") == pytest.approx(1.0)
    assert hr.worst_case_usd("L40S") == pytest.approx(1.0)


def test_job_timeout_with_the_real_prices_is_not_cut_by_the_17_ceiling():
    for gpu in hr.GPUS:
        expected = math.floor(hr.JOB_BUDGET_USD / st.price_per_second(gpu))
        assert hr.job_timeout(gpu) == expected
        assert st.timeout_for(gpu, hr.JOB_BUDGET_USD) < expected  # #17's ceiling would cut it
        assert hr.worst_case_usd(gpu) <= hr.JOB_BUDGET_USD
    assert 4 * hr.JOB_BUDGET_USD <= hr.ISSUE_CAP_USD  # four jobs at their timeout stay in the cap


# --- classify_outcome: one fixture per outcome value, then the precedence -----------------------


@pytest.mark.parametrize(
    ("kind", "outcome"),
    [
        ("ok", "ok"),
        ("timeout", "timeout"),
        ("oom", "oom"),
        ("oom_text", "oom"),
        ("oom_exception", "oom"),
        ("nonfinite_train", "nonfinite"),
        ("nonfinite_inference", "nonfinite"),
        ("wrong_shape", "wrong_output"),
        ("wrong_tokens", "wrong_output"),
        ("error", "error"),
        ("holdout", "error"),
    ],
)
def test_classify_outcome_one_fixture_per_outcome(kind, outcome):
    assert hr.classify_outcome(record(kind)) == outcome
    assert outcome in hr.OUTCOMES


def test_every_outcome_value_is_produced():
    produced = {
        hr.classify_outcome(record(k))
        for k in ("ok", "timeout", "oom", "nonfinite_train", "wrong_shape", "error")
    }
    assert produced == set(hr.OUTCOMES)


def test_timeout_needs_the_remote_call_to_have_raised():
    r = record("timeout")
    assert hr.classify_outcome(r) == "timeout"
    r["seconds"] = 5.0  # the job returned: the text alone is not a timeout
    assert hr.classify_outcome(r) == "error"


def test_precedence_first_match_wins():
    # timeout beats oom
    r = record("timeout")
    r["train_oom"] = {}
    assert hr.classify_outcome(r) == "timeout"
    # oom beats nonfinite and wrong_output
    r = record("oom")
    r["train"] = {"loss_all_finite": False}
    r["inference"] = {"map_shapes_ok": False}
    assert hr.classify_outcome(r) == "oom"
    # nonfinite beats wrong_output
    r = record("nonfinite_train")
    r["inference"] = {"map_shapes_ok": False}
    assert hr.classify_outcome(r) == "nonfinite"
    # wrong_output beats error (ok is false too)
    assert hr.classify_outcome(record("wrong_tokens")) == "wrong_output"
    # error beats ok
    r = record("ok")
    r["ok"] = False
    assert hr.classify_outcome(r) == "error"


def test_token_count_is_compared_with_the_computed_grid():
    r = record("ok", J2)  # 420 px: (420 / 14)^2 = 900
    assert r["positions"]["encoder_token_count"] == 900
    assert hr.classify_outcome(r) == "ok"
    r["positions"]["encoder_token_count"] = 400  # the grid of 280 px
    assert hr.classify_outcome(r) == "wrong_output"


# --- launch_check -------------------------------------------------------------------------------


def test_a_first_job_with_nothing_done_is_allowed(round_prices):
    assert check(J1) == []


def test_wrong_seed(round_prices):
    assert check(J1, seed=8) == ["wrong_seed"]
    assert check(J1, seed=0) == ["wrong_seed"]


@pytest.mark.parametrize("job", [(140, "L4"), (280, "T4"), (999, "L4"), (280, "l4"), (420, "H100")])
def test_not_a_job(job, round_prices):
    assert check(job) == ["not_a_job"]


def test_earlier_job_missing(round_prices):
    assert check(J2) == ["earlier_job_missing"]
    assert check(J4, results=[record(job=J1), record(job=J2)]) == [
        "earlier_job_missing"
    ]  # J3 absent
    assert check(J2, results=[record(job=J1)]) == []
    assert check(J4, results=[record(job=j, stamp=j[1]) for j in (J1, J2, J3)]) == []


def test_an_earlier_job_that_failed_still_counts_as_done(round_prices):
    assert check(J2, results=[record("oom", J1)]) == []  # oom is a result, the next job may start
    assert check(J2, results=[record("error", J1)]) == []


@pytest.mark.parametrize("kind", ["ok", "oom", "timeout", "nonfinite_train", "wrong_shape"])
def test_already_done_after_any_outcome_but_error(kind, round_prices):
    assert check(J1, results=[record(kind)]) == ["already_done"]


def test_a_first_attempt_with_error_allows_one_rerun(round_prices):
    assert check(J1, results=[record("error")]) == []


def test_two_attempts_allow_no_third(round_prices):
    two = [record("error", stamp="A"), record("error", stamp="B")]
    assert check(J1, results=two) == ["rerun_used"]
    three = [*two, record("error", stamp="C")]
    assert check(J1, results=three) == ["rerun_used"]


def test_a_rerun_that_succeeded_is_already_done(round_prices):
    assert check(J1, results=[record("error", stamp="A"), record("ok", stamp="B")]) == [
        "already_done"
    ]


def test_attempts_of_other_jobs_do_not_count(round_prices):
    others = [record("error", J3, stamp="A"), record("error", J3, stamp="B")]
    assert check(J1, results=others) == []


def test_cap_exactly_at_the_cap_is_allowed_and_just_over_is_refused(round_prices):
    # worst case of a job is $1.00; J1 is done with cost 3.00, so J2 would end at exactly $4.00
    assert check(J2, results=[record(job=J1, cost=3.0)]) == []
    assert check(J2, results=[record(job=J1, cost=3.01)]) == ["over_cap"]
    assert check(J2, results=[record(job=J1, cost=3.0)], cap_usd=3.99) == ["over_cap"]


def test_the_default_cap_is_this_issues_not_17s(round_prices):
    # spent 2.5 + 1.0 = 3.5 is over #17's $3.00 but inside this issue's $4.00; 3.5 + 1.0 is over
    assert check(J2, results=[record(job=J1, cost=2.5)]) == []
    assert check(J2, results=[record(job=J1, cost=3.5)]) == ["over_cap"]


def test_failed_and_rerun_runs_count_towards_the_cap(round_prices):
    runs = [record("error", J1, stamp="A", cost=1.5), record("oom", J1, stamp="B", cost=1.6)]
    assert check(J2, results=runs) == ["over_cap"]  # 3.1 + 1.0 > 4.0
    assert check(J2, results=[record("error", J1, cost=None)]) == []  # a missing cost counts as 0


def test_the_cap_uses_the_worst_case_of_the_requested_gpu(round_prices, monkeypatch):
    monkeypatch.setitem(st.GPU_USD_PER_SECOND, "L40S", 0.004)  # timeout 250 s, worst case 1.00
    done = [record(job=j, stamp=j[1], cost=0.0) for j in (J1, J2)]
    assert hr.worst_case_usd("L40S") == pytest.approx(1.0)
    assert check(J3, results=[*done[:1], record(job=J2, cost=3.0)]) == []
    assert check(J3, results=[*done[:1], record(job=J2, cost=3.2)]) == ["over_cap"]


def test_several_refusals_come_back_in_the_order_of_refusals(round_prices):
    assert check(J4, seed=1, results=[record(job=J1, cost=9.0)]) == [
        "earlier_job_missing",
        "over_cap",
        "wrong_seed",
    ]
    assert check((140, "L4"), seed=1) == ["not_a_job", "wrong_seed"]


def test_every_refusal_id_can_be_produced(round_prices):
    produced = set()
    produced |= set(check(J1, seed=1))
    produced |= set(check((140, "L4")))
    produced |= set(check(J2))
    produced |= set(check(J1, results=[record("ok")]))
    produced |= set(check(J1, results=[record("error", stamp="A"), record("error", stamp="B")]))
    produced |= set(check(J2, results=[record(job=J1, cost=9.0)]))
    assert produced == set(hr.REFUSALS)


def test_job_of_attempts_of_and_spent(round_prices):
    a, b = record(job=J1, stamp="B", cost=0.25), record(job=J1, stamp="A", cost=0.5)
    assert hr.job_of(a) == J1
    assert hr.job_of({"gpu": "L4"}) is None
    assert [r["run_id"] for r in hr.attempts_of([a, b], *J1)] == [b["run_id"], a["run_id"]]
    assert hr.attempts_of([a, b], *J2) == []
    assert hr.spent_usd([a, b, {"cost_usd_upper": None}, {}]) == pytest.approx(0.75)


# --- the position check -------------------------------------------------------------------------


class FakeEncoder:
    """Stands in for the DINOv2 encoder: a pos_embed with a shape, a method, named submodules."""

    interpolate_offset = 0.1
    interpolate_antialias = False

    def __init__(self, modules, pos_shape=(1, 1370, 384), interpolate=True):
        self.pos_embed = SimpleNamespace(shape=pos_shape)
        self._modules = modules
        if interpolate:
            self.interpolate_pos_encoding = lambda x, w, h: x

    def named_modules(self):
        return [(name, object()) for name in self._modules]


def test_describe_encoder_for_an_interpolating_encoder():
    enc = FakeEncoder(["", "blocks", "blocks.0.attn.qkv", "patch_embed.proj"])
    got = hr.describe_encoder(enc, encoder_token_count=2116, prefix_token_count=5)
    assert got == {
        "pos_embed_shape": [1, 1370, 384],
        "has_interpolate_pos_encoding": True,
        "rope_module_names": [],
        "interpolate_offset": 0.1,
        "interpolate_antialias": False,
        "encoder_token_count": 2116,
        "prefix_token_count": 5,
    }


def test_describe_encoder_finds_rope_modules_case_insensitively_by_name():
    enc = FakeEncoder(["blocks.0.rope_embed", "rope", "ROPE_x", "blocks.0.attn", "Rope.inner"])
    got = hr.describe_encoder(enc, encoder_token_count=1, prefix_token_count=1)
    assert got["rope_module_names"] == ["ROPE_x", "Rope.inner", "blocks.0.rope_embed", "rope"]


def test_describe_encoder_without_the_attributes_records_none():
    enc = SimpleNamespace(named_modules=lambda: [])
    got = hr.describe_encoder(enc, encoder_token_count=4, prefix_token_count=1)
    assert got["pos_embed_shape"] is None and got["has_interpolate_pos_encoding"] is False
    assert got["interpolate_offset"] is None and got["interpolate_antialias"] is None


def test_positions_problem_compares_with_the_grid():
    assert hr.positions_problem({"encoder_token_count": 400}, 280) is None  # (280 / 14)^2
    assert hr.positions_problem({"encoder_token_count": 900}, 420) is None
    text = hr.positions_problem({"encoder_token_count": 401}, 280)
    assert text is not None and "401" in text and "400" in text
    assert hr.positions_problem({}, 280) is not None
