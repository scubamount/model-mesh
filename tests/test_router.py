"""The router: which model is asked next, and what a failure means.

A function stands in for the provider.
"""

from __future__ import annotations

import time

import pytest

from model_mesh.index import Index, OK
from model_mesh.router import Attempt, Router, RouterConfig


class FakeTransport:
    """A list of answers for each model, one for each call. After that every answer is good."""

    def __init__(self, script: dict[str, list[tuple[int, dict]]] | None = None):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls: list[str] = []

    def __call__(self, url, body, headers, timeout):
        model = body["model"]
        self.calls.append(model)
        seq = self.script.get(model)
        if seq:
            return seq.pop(0)
        return 200, {"choices": [{"message": {"content": '{"facts": ["x"]}'}}],
                     "model": model}


@pytest.fixture()
def index(tmp_path):
    return Index(tmp_path / "mesh.db")


def make_router(index, script=None, **cfg_kw):
    t = FakeTransport(script)
    cfg = RouterConfig(**cfg_kw) if cfg_kw else RouterConfig()
    r = Router(index, "http://up.example/v1", "k", cfg, transport=t)
    return r, t


PROBE = [{"role": "user", "content": "say OK"}]


# --- the provider's list

def test_catalog_sync_marks_new_and_eol(index):
    r1 = index.sync_catalog("nim", {"a", "b"})
    assert sorted(r1["new"]) == ["a", "b"]
    r2 = index.sync_catalog("nim", {"b", "c"})
    assert r2["new"] == ["c"] and r2["eol"] == ["a"]
    assert sorted(index.live_models("nim")) == ["b", "c"]
    # It is marked and not deleted.
    assert index.breaker_get("a")["state"] == "gone"


def test_eol_model_can_return(index):
    index.sync_catalog("nim", {"a"})
    index.sync_catalog("nim", set())          # a leaves the list
    r = index.sync_catalog("nim", {"a"})      # and comes back
    assert r["returned"] == ["a"]
    assert index.live_models("nim") == ["a"]
    assert index.breaker_get("a")["state"] == "healthy"


def test_request_time_410_marks_gone_immediately(index):
    """Not only a discovery pass finds out that a model is gone."""
    # The names put the gone model first.
    index.sync_catalog("nim", {"a-dead", "b-alive"})
    router, t = make_router(index, {"a-dead": [(410, {"detail": "EOL"})]})
    res = router.route(["a-dead", "b-alive"], {"messages": []}, "retain")
    assert res.ok and res.model_id == "b-alive"
    assert index.breaker_get("a-dead")["state"] == "gone"
    assert "a-dead" not in index.live_models("nim")
    # It is not asked again.
    res2 = router.route(["a-dead", "b-alive"], {"messages": []}, "retain")
    assert res2.attempts[0].model_id == "b-alive"


# --- one after the other

def test_cascade_on_transient(index):
    router, t = make_router(index, {"m1": [(429, {})], "m2": [(503, {})]})
    res = router.route(["m1", "m2", "m3"], {"messages": []}, "retain")
    assert res.ok and res.model_id == "m3"
    assert [a.model_id for a in res.attempts] == ["m1", "m2", "m3"]


def test_auth_never_poisons_breaker(index):
    router, t = make_router(index, {"m1": [(401, {})]})
    res = router.route(["m1", "m2"], {"messages": []}, "retain")
    assert res.ok and res.model_id == "m2"
    b = index.breaker_get("m1")
    assert b["state"] == "auth" and b["consec_fails"] == 0


def test_malformed_upstream_body_is_transient(index):
    router, t = make_router(index, {"m1": [(599, {"error": "malformed"})]})
    res = router.route(["m1", "m2"], {"messages": []}, "retain")
    assert res.ok and res.model_id == "m2"


# --- the breaker

def test_breaker_opens_after_threshold(index):
    fails = [(500, {})] * 3
    router, t = make_router(index, {"m1": list(fails)}, breaker_threshold=3)
    for _ in range(3):
        router.route(["m1"], {"messages": []}, "retain")
    assert index.breaker_get("m1")["state"] == "down"
    # While it rests, it is not asked.
    res = router.route(["m1", "m2"], {"messages": []}, "retain")
    assert res.attempts[0].model_id == "m2"


def test_breaker_recovers_and_closes(index):
    router, t = make_router(index, {"m1": [(500, {})] * 3},
                            breaker_threshold=3, breaker_cooldown_s=0.01)
    for _ in range(3):
        router.route(["m1"], {"messages": []}, "retain")
    assert index.breaker_get("m1")["state"] == "down"
    time.sleep(0.02)
    res = router.route(["m1"], {"messages": []}, "retain")   # the one try after the rest
    assert res.ok
    assert index.breaker_get("m1")["state"] == "healthy"


def test_breaker_reopen_doubles_cooldown(index):
    router, t = make_router(index, {"m1": [(500, {})] * 4},
                            breaker_threshold=3, breaker_cooldown_s=0.01)
    for _ in range(3):
        router.route(["m1"], {"messages": []}, "retain")
    time.sleep(0.02)
    router.route(["m1"], {"messages": []}, "retain")   # that one fails too
    b = index.breaker_get("m1")
    assert b["state"] == "down" and b["cooldown_s"] >= 0.02


# --- the order

def test_ranking_prefers_stable_model(index):
    # One is always quick, the other one only half of the time.
    for _ in range(20):
        index.ensure_model("m_fast")
        index.record("m_fast", "retain", "request", OK, 100.0)
    for i in range(20):
        index.ensure_model("m_spiky")
        index.record("m_spiky", "retain", "request", OK,
                      80.0 if i % 2 else 9000.0)
    router, t = make_router(index)
    order = router.ranked(["m_spiky", "m_fast"], "retain")
    assert order[0] == "m_fast"


def test_unknown_models_rank_after_scored_but_stay(index):
    for _ in range(5):
        index.ensure_model("known")
        index.record("known", "retain", "request", OK, 100.0)
    router, t = make_router(index)
    order = router.ranked(["newcomer", "known"], "retain")
    assert order == ["known", "newcomer"]


# --- the second round: a test question

def test_total_miss_reprobe_rescues(index):
    """The first round fails. A model that passes a test question now is asked."""
    script = {
        "m1": [(500, {})] * 4,   # also for the test question
        "m2": [(500, {})] * 4,
    }
    router, t = make_router(index, script, max_attempts=2)
    res = router.route(["m1", "m2", "m3"], {"messages": []}, "retain",
                       probe_messages=PROBE)
    assert res.ok and res.model_id == "m3" and res.reprobed


def test_total_miss_without_probe_messages_fails_with_evidence(index):
    script = {"m1": [(500, {})], "m2": [(502, {})]}
    router, t = make_router(index, script, max_attempts=2)
    res = router.route(["m1", "m2"], {"messages": []}, "retain")
    assert not res.ok
    assert {a.model_id for a in res.attempts} == {"m1", "m2"}
    assert all(a.status.startswith("http-") for a in res.attempts)


# --- the record

def test_real_traffic_lands_in_index(index):
    index.ensure_model("m1")
    router, t = make_router(index)
    router.route(["m1"], {"messages": [{"role": "user", "content": "hi"}]},
                 "retain")
    s = index.score("m1", "retain")
    assert s is not None and s.n == 1 and s.success_rate == 1.0


# --- the rules about evidence

def test_intermittent_model_skipped_by_success_floor(index):
    """It never fails three times in a row, so the breaker does not see it."""
    for i in range(8):
        index.ensure_model("flaky")
        index.record("flaky", "retain", "request",
                     OK if i % 4 == 0 else "timeout",
                     100.0 if i % 4 == 0 else None)
    router, t = make_router(index)
    assert index.breaker_get("flaky")["state"] == "healthy"   # the breaker sees nothing
    assert router.ranked(["flaky", "good"], "retain") == ["good"]  # the rule does


def test_success_floor_is_per_op_class(index):
    """A model can be bad in one lane and good in another."""
    for i in range(8):
        index.ensure_model("m")
        index.record("m", "retain", "request",
                     OK if i < 3 else "http-400", 200.0)
    for _ in range(5):
        index.ensure_model("m")
        index.record("m", "consolidation", "request", OK, 500.0)
    router, t = make_router(index)
    assert router.ranked(["m"], "retain") == []
    assert router.ranked(["m"], "consolidation") == ["m"]


def test_floor_needs_min_samples(index):
    index.ensure_model("new")
    index.record("new", "retain", "request", "timeout", None)
    router, t = make_router(index)
    assert router.ranked(["new"], "retain") == ["new"]


def test_latency_floor_excludes_a_model_that_eats_the_cascade_budget(index):
    """It answers more often than not, but its answers are too slow. The ceiling follows from
    the time limit of the lane, so the test sets that one: 90 seconds."""
    for i in range(10):                     # 70% success, all of them slow
        index.ensure_model("slow")
        index.record("slow", "retain", "request",
                     OK if i % 10 < 7 else "timeout", 96_900.0)
    index.ensure_model("fast")
    index.record("fast", "retain", "request", OK, 5_000.0)
    router, t = make_router(index, request_timeout_s_by_op_class={})
    s = index.score("slow", "retain")
    assert s.success_rate > 0.5   # the success rule lets it pass
    assert router.ranked(["slow", "fast"], "retain") == ["fast"]


def test_latency_floor_respects_min_samples(index):
    index.ensure_model("cold")
    index.record("cold", "retain", "request", OK, 300_000.0)
    router, t = make_router(index)
    assert router.ranked(["cold"], "retain") == ["cold"]


def test_latency_floor_is_per_op_class(index):
    """The two lanes get different time limits here, so their ceilings differ."""
    for _ in range(6):
        index.ensure_model("m")
        index.record("m", "retain", "request", OK, 96_900.0)     # too slow
        index.ensure_model("m")
        index.record("m", "consolidation", "request", OK, 40_000.0)  # fine
    router, t = make_router(
        index, request_timeout_s_by_op_class={"retain": 90.0,
                                              "consolidation": 135.0})
    assert router.ranked(["m"], "retain") == []
    assert router.ranked(["m"], "consolidation") == ["m"]


def test_latency_floor_leaves_room_for_a_second_attempt(index):
    cfg = RouterConfig()
    assert 2 * (cfg.max_p95_ms_for_eligibility / 1000.0) < cfg.total_budget_s


def test_dead_slow_alternator_is_ineligible(index):
    """It fails more often than it answers, so the success rule leaves it out."""
    for i in range(12):
        index.ensure_model("alt")
        index.record("alt", "retain", "request",
                     OK if i % 3 == 0 else "http-598",
                     61_000.0 if i % 3 == 0 else 135_000.0)
    index.ensure_model("fast")
    index.record("fast", "retain", "request", OK, 5_000.0)
    router, t = make_router(index)
    s = index.score("alt", "retain")
    assert s.success_rate < router.cfg.min_success_rate
    assert router.ranked(["alt", "fast"], "retain") == ["fast"]


def test_occasional_overload_is_not_a_verdict(index):
    """A failure has cost the model a rest already. How long it took does not count."""
    index.ensure_model("flaky")
    for i in range(20):
        ok = i % 7 != 0                       # ~0.86 success
        index.record("flaky", "retain", "request",
                     OK if ok else "http-598",
                     40_000.0 if ok else 135_000.0)
    router, t = make_router(index)
    s = index.score("flaky", "retain")
    assert s.success_rate > router.cfg.min_success_rate
    assert s.p95_all_ms > router.cfg.latency_ceiling_ms("retain")  # the failures took long
    assert router.eligible("flaky", "retain") is True


def test_fast_model_with_cheap_failures_stays_eligible(index):
    for i in range(10):
        index.ensure_model("quick-fail")
        index.record("quick-fail", "retain", "request",
                     OK if i % 10 < 9 else "http-500",
                     8_000.0 if i % 10 < 9 else 12_000.0)
    router, t = make_router(index)
    assert router.ranked(["quick-fail"], "retain") == ["quick-fail"]


def test_latency_ceiling_tracks_the_op_class_request_budget(index):
    """A lane with more time also lets slower models in."""
    for _ in range(6):
        index.ensure_model("slow")
        # More than the 75 seconds of most lanes, less than the 135 of this one.
        index.record("slow", "reflect", "request", OK, 80_500.0)
    router, t = make_router(index)
    assert router.ranked(["slow"], "reflect") == ["slow"]


def test_latency_ceiling_still_bounds_two_attempts_per_op_class(index):
    cfg = RouterConfig()
    for op in set(cfg.request_timeout_s_by_op_class) | {None}:
        ceiling_s = cfg.latency_ceiling_ms(op) / 1000.0
        assert 2 * ceiling_s <= cfg.total_budget_s, op


def test_http_400_not_retried_and_not_breaker_counted(index):
    router, t = make_router(index, {"m1": [(400, {"detail": "bad payload"})]})
    res = router.route(["m1", "m2"], {"messages": []}, "retain")
    assert res.ok and res.model_id == "m2"
    b = index.breaker_get("m1")
    assert b["state"] == "healthy" and b["consec_fails"] == 0   # not transient
    assert "not retryable" in res.attempts[0].detail


def test_config_defaults_match_dataclass(index):
    """The defaults stand in two files. Those in config.py count when the server runs."""
    import dataclasses

    from model_mesh.config import DEFAULTS
    rc = RouterConfig()
    drift = {
        k: (v, getattr(rc, k))
        for k, v in DEFAULTS["router"].items()
        if hasattr(rc, k) and getattr(rc, k) != v
    }
    assert not drift
    missing_in_cfg = (
        {f.name for f in dataclasses.fields(RouterConfig)}
        - set(DEFAULTS["router"].keys())
    )
    assert not missing_in_cfg


def test_budget_fits_three_full_price_timeouts(index):
    """The time ends a request, and not the number of models."""
    cfg = RouterConfig()
    assert 3 * cfg.request_timeout_s < cfg.total_budget_s
    assert cfg.max_attempts > cfg.total_budget_s / cfg.request_timeout_s


def test_cheap_rejects_do_not_exhaust_the_cascade(index):
    """Seven quick refusals take no time, so the eighth model still gets its turn."""
    script: dict[str, list[tuple[int, dict]]] = {
        f"m{i}": [(400, {"detail": "bad payload"})] for i in range(1, 8)
    }
    script["m8"] = [(200, {"choices": [{"message": {"content": '{"facts": ["ok"]}'}}]})]
    router, t = make_router(index, script)
    res = router.route([f"m{i}" for i in range(1, 9)], {"messages": []}, "retain")
    assert res.ok and res.model_id == "m8"


def test_cascade_respects_total_budget(index):
    """The request ends before the client gives up."""
    def slow_transport(url, body, headers, timeout):
        time.sleep(0.05)
        return 500, {}
    r = Router(index, "http://up/v1", "k",
               RouterConfig(max_attempts=5, total_budget_s=0.12),
               transport=slow_transport)
    res = r.route(["m1", "m2", "m3", "m4", "m5"], {"messages": []}, "retain")
    assert not res.ok
    assert any(a.status == "skipped-budget" for a in res.attempts)
    assert len(res.attempts) < 5


def test_per_attempt_timeout_shrinks_to_remaining_budget(index):
    """60 seconds, so that there is time for one useful try at least."""
    seen = []

    def capture(url, body, headers, timeout):
        seen.append(timeout)
        return 500, {}
    r = Router(index, "http://up/v1", "k",
               RouterConfig(max_attempts=3, request_timeout_s=120.0,
                            total_budget_s=60.0),
               transport=capture)
    r.route(["m1", "m2", "m3"], {"messages": []}, "retain")
    assert seen and all(t <= 60.0 for t in seen)
    assert seen == sorted(seen, reverse=True), seen


# --- the key

def test_keyless_start_does_not_permanently_brick_every_model(index):
    """The state is kept in a file, so this rest has to end by itself."""
    keyless = Router(index, "http://up/v1", "",
                     RouterConfig(auth_cooldown_s=0.01),
                     transport=lambda u, b, h, t: (401, {"error": "unauthorized"}))
    keyless.route(["m1", "m2", "m3"], {"messages": []}, "retain")
    assert all(index.breaker_get(m)["state"] == "auth" for m in ("m1", "m2", "m3"))

    time.sleep(0.02)                       # the rest is over
    fixed, _ = make_router(index)          # the same file, and the key is right
    assert fixed.ranked(["m1", "m2", "m3"], "retain") != []
    assert fixed.route(["m1"], {"messages": []}, "retain").ok


def test_auth_is_skipped_while_cooling(index):
    r = Router(index, "http://up/v1", "", RouterConfig(auth_cooldown_s=300.0),
               transport=lambda u, b, h, t: (401, {}))
    r.route(["m1"], {"messages": []}, "retain")
    assert r.ranked(["m1"], "retain") == []      # not retried immediately


def test_reprobe_arm_reconsiders_auth_models(index):
    """The key may be right by now."""
    index.breaker_set("m1", state="auth", cooldown_until=time.time() + 9999)
    r, t = make_router(index)
    res = r.route(["m1"], {"messages": []}, "retain", probe_messages=PROBE)
    assert res.ok and res.reprobed


def test_api_key_read_at_call_time(index):
    """A new key works without a restart."""
    box = {"k": ""}
    seen = []

    def capture(url, body, headers, timeout):
        seen.append(headers["Authorization"])
        return 200, {"choices": [{"message": {"content": '{"facts":["x"]}'}}]}
    r = Router(index, "http://up/v1", lambda: box["k"], RouterConfig(),
               transport=capture)
    r.route(["m1"], {"messages": []}, "retain")
    box["k"] = "LATER-KEY"
    r.route(["m1"], {"messages": []}, "retain")
    assert seen == ["Bearer ", "Bearer LATER-KEY"]


def test_resolve_api_key_falls_back_to_file(tmp_path, monkeypatch):
    from model_mesh.config import resolve_api_key
    f = tmp_path / ".env"
    f.write_text('OTHER=1\nNVIDIA_API_KEY="file-key"\n')
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert resolve_api_key("NVIDIA_API_KEY", f) == "file-key"
    monkeypatch.setenv("NVIDIA_API_KEY", "env-key")
    assert resolve_api_key("NVIDIA_API_KEY", f) == "env-key"   # the environment comes first
    assert resolve_api_key("MISSING_VAR", f) == ""


@pytest.mark.parametrize("end", ["\n", "\r", "\r\n", " "])
def test_a_line_break_at_the_end_of_the_key_is_no_part_of_it(tmp_path, monkeypatch, end):
    from model_mesh.config import resolve_api_key
    f = tmp_path / ".env"
    f.write_bytes(f"NVIDIA_API_KEY=file-key{end}".encode())
    monkeypatch.setenv("NVIDIA_API_KEY", end)
    assert resolve_api_key("NVIDIA_API_KEY", f) == "file-key"
    monkeypatch.setenv("NVIDIA_API_KEY", f"env-key{end}")
    assert resolve_api_key("NVIDIA_API_KEY", f) == "env-key"


def test_reject_is_logged_with_upstream_reason(index, caplog):
    """The log has the reason of the provider, and not only the code."""
    r, _ = make_router(index, {"m1": [(400, {"error": "Already borrowed"})]})
    with caplog.at_level("WARNING", logger="model_mesh.router"):
        r.route(["m1", "m2"], {"messages": [{"content": "hi"}]}, "retain")
    rec = [x for x in caplog.records if "reject" in x.getMessage()]
    assert rec
    msg = rec[0].getMessage()
    assert "Already borrowed" in msg
    assert "op_class=retain" in msg and "m1" in msg


def test_transient_failure_is_logged(index, caplog):
    r, _ = make_router(index, {"m1": [(503, {"error": "overloaded"})]})
    with caplog.at_level("WARNING", logger="model_mesh.router"):
        r.route(["m1", "m2"], {"messages": [{"content": "hi"}]}, "retain")
    rec = [x for x in caplog.records if "transient" in x.getMessage()]
    assert rec
    assert "overloaded" in rec[0].getMessage()


# --- answers in the wrong form

BAD_200 = (200, {"choices": [{"message": {"content": "Sure! Here are the facts:"}}]})


def test_fidelity_fail_is_recorded_not_ok(index):
    """If it counted as a success, the worst answers would come first."""
    index.ensure_model("m1")
    router, _ = make_router(index, {"m1": [BAD_200]})
    res = router.route(["m1"], {"messages": []}, "retain")
    s = index.score("m1", "retain")
    assert s is not None and s.n == 1 and s.success_rate == 0.0, vars(s)
    # No other model is left, so the client gets an error and not the wrong answer.
    assert not res.ok and res.response is None
    assert res.attempts[0].status == "fidelity-fail"


def test_fidelity_fail_cascades_instead_of_serving_prose(index):
    """The names put the model with the wrong answer first."""
    script = {
        "a-leak": [BAD_200],
        "b-good": [(200, {"choices": [
            {"message": {"content": '{"facts": ["x"]}'}}]})],
    }
    router, _ = make_router(index, script)
    res = router.route(["a-leak", "b-good"], {"messages": []}, "retain",
                       probe_messages=PROBE)
    assert res.ok and res.model_id == "b-good"
    assert [a.status for a in res.attempts] == ["fidelity-fail", "ok"]


def test_two_consecutive_fidelity_fails_drop_model_from_ranking(index):
    """test_fidelity_cooldown.py tests how long."""
    index.ensure_model("m-bad")
    index.ensure_model("m-alt")
    script = {"m-bad": [BAD_200] * 3}
    router, t = make_router(index, script)
    router.route(["m-bad"], {"messages": []}, "retain")   # strike 1
    router.route(["m-bad"], {"messages": []}, "retain")   # strike 2
    assert router.ranked(["m-bad", "m-alt"], "retain") == ["m-alt"]
    index.ensure_model("m-bad")
    # One success ends the rest. More of them satisfy the success rule.
    index.record("m-bad", "retain", "probe", OK, 900.0)
    for _ in range(2):
        index.ensure_model("m-bad")
        index.record("m-bad", "retain", "probe", OK, 900.0)
    assert "m-bad" in router.ranked(["m-bad", "m-alt"], "retain")


def test_one_fidelity_fail_does_not_exile_a_model(index):
    script = {"m1": [BAD_200]}
    router, _ = make_router(index, script)
    router.route(["m1"], {"messages": []}, "retain")
    assert router.ranked(["m1"], "retain") == ["m1"]


def test_probe_verdict_reports_rejected_for_fidelity_fail(index):
    """A wrong form says something about the model. `busy` would say nothing."""
    script = {"m1": [BAD_200]}
    r, _ = make_router(index, script)
    verdict, detail = r.probe_verdict("m1", "retain", PROBE)
    assert verdict == "rejected", (verdict, detail)
    assert "fidelity" in detail


# --- what the result says about the second round

def test_reprobed_false_when_budget_exhausts_before_any_probe(index):
    """There was no time for a test question."""
    r = Router(index, "http://up/v1", "k",
               RouterConfig(total_budget_s=0.05, request_timeout_s=0.04,
                            probe_timeout_s=45.0),
               transport=lambda u, b, h, t: (time.sleep(t), (500, {}))[1])
    res = r.route(["m1", "m2"], {"messages": []}, "retain",
                  probe_messages=PROBE)
    assert not res.ok and res.reprobed is False


def test_reprobed_true_only_after_a_probe_ran(index):
    script = {"m1": [(500, {})], "m2": [(500, {})]}
    router, _ = make_router(index, script)
    res = router.route(["m1", "m2"], {"messages": []}, "retain",
                       probe_messages=PROBE)
    assert res.ok and res.reprobed is True


# --- the third round: the rest

def test_sweep_reaches_ineligible_when_floors_exclude_everything(index):
    """The rules leave out every model. The last round asks them all the same."""
    # Four failures each, so the success rule leaves them out.
    for m in ("m1", "m2", "m3"):
        index.ensure_model(m)
        for _ in range(4):
            index.record(m, "retain", "probe", "http-500", 1000.0)
    ok_body = {"choices": [{"message": {"content": '{"facts": ["x"]}'}}],
               "model": "m1"}
    # All fail the test question. Then m1 answers.
    script = {
        "m1": [(500, {}), (200, ok_body)],
        "m2": [(500, {})],
        "m3": [(500, {})],
    }
    router, t = make_router(index, script)
    res = router.route(["m1", "m2", "m3"], {"messages": []}, "retain",
                       probe_messages=PROBE)
    assert res.ok and res.model_id == "m1" and res.swept
    assert t.calls.count("m1") == 2      # test question, request


def test_sweep_reaches_candidates_beyond_max_attempts(index):
    """Only the last model works, and the first round does not come that far."""
    cands = ["c1", "c2", "c3", "h1", "h2", "h3", "h4", "h5", "h6", "z-reserve"]
    script = {m: [(500, {})] for m in ("c1", "c2", "c3",
                                       "h1", "h2", "h3",
                                       "h4", "h5", "h6")}
    router, t = make_router(index, script,
                            max_attempts=3, reprobe_top_n=0,
                            probe_timeout_s=45.0, total_budget_s=280.0)
    res = router.route(cands, {"messages": []}, "retain",
                       probe_messages=PROBE)
    assert res.ok and res.model_id == "z-reserve" and res.swept
    assert t.calls.count("z-reserve") == 1
    # No model is asked twice.
    for m in ("c1", "c2", "c3"):
        assert t.calls.count(m) == 1


def test_sweep_runs_after_full_reprobe_miss(index):
    """The first model passes the test question and then fails the request."""
    ok_body = {"choices": [{"message": {"content": '{"facts": ["x"]}'}}],
               "model": "a-arm1"}
    # In the order of the calls: first round, test question, request.
    script = {
        "a-arm1": [(500, {}), (200, ok_body), (500, {})],
        "b-probe-busy": [(500, {}), (500, {}), (500, {})],
        "d-sweep": [(500, {})],
    }
    router, t = make_router(index, script, max_attempts=1, reprobe_top_n=4)
    res = router.route(["a-arm1", "b-probe-busy", "d-sweep"],
                       {"messages": []}, "retain", probe_messages=PROBE)
    assert res.ok and res.model_id == "d-sweep"
    assert res.swept
    assert t.calls.count("a-arm1") == 3      # first round, test question, request
    assert t.calls.count("b-probe-busy") == 2
    assert t.calls.count("d-sweep") == 2     # test question, request


def test_sweep_dedupes_against_reprobe_dials(index):
    """A model that the second round has asked is not asked again."""
    ok_b = {"choices": [{"message": {"content": '{"facts": ["x"]}'}}],
            "model": "b-mid"}
    # In the order of the calls: first round, test question, request.
    script = {
        "a-head": [(500, {}),
                   (200, {**ok_b, "model": "a-head"}),
                   (500, {})],
        "b-mid": [(200, ok_b), (500, {})],
        "c-mid": [(200, {**ok_b, "model": "c-mid"}), (500, {})],
        "e-tail": [(500, {})],
    }
    router, t = make_router(index, script,
                            max_attempts=1, reprobe_top_n=4)
    res = router.route(["a-head", "b-mid", "c-mid", "e-tail"],
                       {"messages": []}, "retain", probe_messages=PROBE)
    assert res.ok and res.model_id == "e-tail" and res.swept
    assert t.calls.count("a-head") == 3    # first round, test question, request
    assert t.calls.count("b-mid") == 2     # test question, request
    assert t.calls.count("c-mid") == 2
    assert t.calls.count("e-tail") == 2    # test question, request


def test_sweep_skips_gone_models(index):
    """Another request finds out that z-late is gone, after this one has made its order."""
    index.ensure_model("a-marker")
    index.ensure_model("z-late")

    def transport(url, body, headers, timeout):
        if body["model"] == "a-marker":
            index.mark_gone("z-late", "http-404")
        return 500, {}
    r = Router(index, "http://up/v1", "k", RouterConfig(
        max_attempts=1, reprobe_top_n=4), transport=transport)
    res = r.route(["a-marker", "z-late"], {"messages": []}, "retain",
                  probe_messages=PROBE)
    assert not res.ok
    assert not [a for a in res.attempts if a.model_id == "z-late"]


def test_sweep_respects_budget(index):
    r = Router(index, "http://up/v1", "k",
               RouterConfig(total_budget_s=0.05, request_timeout_s=0.04),
               transport=lambda u, b, h, t: (time.sleep(t), (500, {}))[1])
    cands = [f"m{i}" for i in range(12)]
    res = r.route(cands, {"messages": []}, "retain", probe_messages=None)
    assert not res.ok
    dial_statuses = [a.status for a in res.attempts if a.status != "skipped-budget"]
    assert all(s != OK for s in dial_statuses)


def test_sweep_skips_models_in_open_breaker_cooldown(index):
    """It would most likely fail again, and its rest would start anew."""
    index.ensure_model("a-live")
    index.ensure_model("z-down")
    index.breaker_set("z-down", state="down", consec_fails=5,
                      cooldown_s=30.0, cooldown_until=time.time() + 30)
    seen = []

    def transport(url, body, headers, timeout):
        seen.append(body["model"])
        return 500, {}
    r = Router(index, "http://up/v1", "k", RouterConfig(
        max_attempts=1, reprobe_top_n=0), transport=transport)
    r.route(["a-live", "z-down"], {"messages": []}, "retain", probe_messages=PROBE)
    assert "z-down" not in seen


def test_down_model_failing_again_climbs_cooldown_ladder(index):
    index.ensure_model("m")
    index.breaker_set("m", state="down", consec_fails=4,
                      cooldown_s=30.0, cooldown_until=time.time() - 1)
    r = Router(index, "http://up/v1", "k", RouterConfig(),
               transport=lambda *a: (500, {}))
    r._on_transient_fail("m")
    assert index.breaker_get("m")["cooldown_s"] == 60.0
