"""Behavior tests for the model-mesh router + index.

Every test here stands for something that went wrong with a fixed list of models:
EOL models must be detected at request time, fallbacks must be real,
breakers must open AND close, and the re-probe arm must rescue a total miss.
Transport is injected; no network.
"""

from __future__ import annotations

import time

import pytest

from model_mesh.index import Index, OK
from model_mesh.router import Attempt, Router, RouterConfig


class FakeTransport:
    """Scriptable upstream: map model_id -> list of (status, payload) popped
    per call; missing/exhausted -> 200 OK."""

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


# --- catalog / EOL ----------------------------------------------------------

def test_catalog_sync_marks_new_and_eol(index):
    r1 = index.sync_catalog("nim", {"a", "b"})
    assert sorted(r1["new"]) == ["a", "b"]
    r2 = index.sync_catalog("nim", {"b", "c"})
    assert r2["new"] == ["c"] and r2["eol"] == ["a"]
    assert sorted(index.live_models("nim")) == ["b", "c"]
    # EOL is data: 'a' still exists in the models table
    assert index.breaker_get("a")["state"] == "gone"


def test_eol_model_can_return(index):
    index.sync_catalog("nim", {"a"})
    index.sync_catalog("nim", set())          # a EOLs
    r = index.sync_catalog("nim", {"a"})      # provider un-deprecates
    assert r["returned"] == ["a"]
    assert index.live_models("nim") == ["a"]
    assert index.breaker_get("a")["state"] == "healthy"


def test_request_time_410_marks_gone_immediately(index):
    """The maverick lesson: EOL detection must not wait for discovery."""
    # Ids chosen so the EOL'd model is dialed FIRST. ranked() breaks exact ties
    # by model id, so a "dead"/"alive" pair puts alive first, it succeeds on
    # attempt one, and the 410 model is never dialed at all — the test would
    # then pass or fail on alphabetical luck rather than on EOL handling.
    # "a-dead" sorts ahead of "b-alive", making the 410 path unavoidable.
    index.sync_catalog("nim", {"a-dead", "b-alive"})
    router, t = make_router(index, {"a-dead": [(410, {"detail": "EOL"})]})
    res = router.route(["a-dead", "b-alive"], {"messages": []}, "retain")
    assert res.ok and res.model_id == "b-alive"
    assert index.breaker_get("a-dead")["state"] == "gone"
    assert "a-dead" not in index.live_models("nim")
    # and it is never tried again
    res2 = router.route(["a-dead", "b-alive"], {"messages": []}, "retain")
    assert res2.attempts[0].model_id == "b-alive"


# --- cascade ----------------------------------------------------------------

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


# --- breaker lifecycle --------------------------------------------------------

def test_breaker_opens_after_threshold(index):
    fails = [(500, {})] * 3
    router, t = make_router(index, {"m1": list(fails)}, breaker_threshold=3)
    for _ in range(3):
        router.route(["m1"], {"messages": []}, "retain")
    assert index.breaker_get("m1")["state"] == "down"
    # while down and cooling, m1 is not even attempted
    res = router.route(["m1", "m2"], {"messages": []}, "retain")
    assert res.attempts[0].model_id == "m2"


def test_breaker_recovers_and_closes(index):
    router, t = make_router(index, {"m1": [(500, {})] * 3},
                            breaker_threshold=3, breaker_cooldown_s=0.01)
    for _ in range(3):
        router.route(["m1"], {"messages": []}, "retain")
    assert index.breaker_get("m1")["state"] == "down"
    time.sleep(0.02)
    res = router.route(["m1"], {"messages": []}, "retain")   # recovery request
    assert res.ok
    assert index.breaker_get("m1")["state"] == "healthy"


def test_breaker_reopen_doubles_cooldown(index):
    router, t = make_router(index, {"m1": [(500, {})] * 4},
                            breaker_threshold=3, breaker_cooldown_s=0.01)
    for _ in range(3):
        router.route(["m1"], {"messages": []}, "retain")
    time.sleep(0.02)
    router.route(["m1"], {"messages": []}, "retain")   # recovery fails
    b = index.breaker_get("m1")
    assert b["state"] == "down" and b["cooldown_s"] >= 0.02


# --- ranking ------------------------------------------------------------------

def test_ranking_prefers_stable_model(index):
    # m_fast: consistently 100ms. m_spiky: median low but wild spikes.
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


# --- the re-probe arm -----------------------------------------------------------

def test_total_miss_reprobe_rescues(index):
    """All ranked candidates fail; a live re-probe finds m3 healthy and the
    request succeeds instead of 503ing. This is the arm the operator asked for."""
    script = {
        "m1": [(500, {})] * 4,   # keep failing through the re-probe too
        "m2": [(500, {})] * 4,
        # m3's first call is the PROBE (succeeds), second is the real request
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


# --- telemetry -------------------------------------------------------------------

def test_real_traffic_lands_in_index(index):
    index.ensure_model("m1")
    router, t = make_router(index)
    router.route(["m1"], {"messages": [{"role": "user", "content": "hi"}]},
                 "retain")
    s = index.score("m1", "retain")
    assert s is not None and s.n == 1 and s.success_rate == 1.0


# --- regressions from the 2026-08-04 live recheck ---------------------------

def test_intermittent_model_skipped_by_success_floor(index):
    """The consecutive-fail breaker CANNOT catch ok/fail alternating: live,
    gpt-oss-20b timed out 6 of 8 retain calls at 120s each without ever hitting
    3 in a row, stayed top-ranked, and every retain paid the timeout first."""
    for i in range(8):
        index.ensure_model("flaky")
        index.record("flaky", "retain", "request",
                     OK if i % 4 == 0 else "timeout",
                     100.0 if i % 4 == 0 else None)
    router, t = make_router(index)
    assert index.breaker_get("flaky")["state"] == "healthy"   # breaker blind
    assert router.ranked(["flaky", "good"], "retain") == ["good"]  # floor catches


def test_success_floor_is_per_op_class(index):
    """nemotron-49b: 43% on retain (http-400) but 100% on consolidation. It must
    stay eligible for the op_class it actually serves."""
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
    """One bad sample must not exile a model — that's what the breaker is for."""
    index.ensure_model("new")
    index.record("new", "retain", "request", "timeout", None)
    router, t = make_router(index)
    assert router.ranked(["new"], "retain") == ["new"]


# --- latency floor -----------------------------------------------------------

def test_latency_floor_excludes_a_model_that_eats_the_cascade_budget(index):
    """Success rate alone is not enough. Live 2026-08-07: llama-3.3-70b sat at
    61% success (ABOVE the 0.5 floor) with p95 96.9s and stayed ranked #2 on
    retain, so two attempts blew total_budget_s=240 and the op wedged in
    'processing' until the watchdog reset it. Ranking already knew it was bad
    (score 51.9 vs 66.4); eligibility did not look at latency at all.

    Pins the 90s request budget this incident actually happened under. The
    ceiling is derived from the budget (latency_ceiling_ms), so leaving the
    budget implicit made this test silently stop testing the floor when retain
    was later raised to 135s — under that budget a 96.9s model is servable and
    SHOULD rank. Same-numbers-different-meaning is how a stale fixture turns
    into a green gate that checks nothing.
    """
    for i in range(10):                     # 70% success, all of them slow
        index.ensure_model("slow")
        index.record("slow", "retain", "request",
                     OK if i % 10 < 7 else "timeout", 96_900.0)
    index.ensure_model("fast")
    index.record("fast", "retain", "request", OK, 5_000.0)
    router, t = make_router(index, request_timeout_s_by_op_class={})
    s = index.score("slow", "retain")
    assert s.success_rate > 0.5             # passes the success floor
    assert router.ranked(["slow", "fast"], "retain") == ["fast"]


def test_latency_floor_respects_min_samples(index):
    """A single slow sample must not exile a model, same rule as the success
    floor — cold starts and one-off spikes are not a verdict."""
    index.ensure_model("cold")
    index.record("cold", "retain", "request", OK, 300_000.0)
    router, t = make_router(index)
    assert router.ranked(["cold"], "retain") == ["cold"]


def test_latency_floor_is_per_op_class(index):
    """Consolidation legitimately runs longer than retain. A model that is slow
    on one op_class must stay eligible for the other, like the success floor.

    Pins per-op_class budgets explicitly: the ceiling derives from them, so the
    two op_classes must differ in BUDGET for this to test what it claims. With
    the shipped defaults both are 135s and a 96.9s model is servable on each —
    the assertion would still pass while proving nothing about per-op_class
    scoping.
    """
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
    """The default must let an attempt run TWICE inside the cascade budget,
    otherwise one slow candidate still consumes the whole failover."""
    cfg = RouterConfig()
    assert 2 * (cfg.max_p95_ms_for_eligibility / 1000.0) < cfg.total_budget_s


def test_dead_slow_alternator_is_ineligible(index):
    """A model that times out more often than it succeeds must be excluded.

    Live 2026-09-13: gemma-4-31b-it on reflect measured 0.36 success with 63%
    http-598 (144 samples that day; 0.46 the day before). That is below
    min_success_rate, so the SUCCESS floor owns this case — it needs no latency
    test at all.

    This fixture used to be a literal 50/50 alternator checked against
    p95_all_ms > ceiling. Both parts were wrong. 50/50 is not what the incident
    measured, and routing p95_all into the latency ceiling made every model that
    ever timed out permanently ineligible: a timeout sample records the
    per-attempt timeout and the ceiling is a fraction of that same timeout, so
    the comparison was true by construction. Live consequence (2026-09-14):
    reflect served 1 of 10 models and consolidation 1 of 9, while the breaker
    reported those same models healthy. The same model recovered to 0.82 success
    the next day and still could not be dialed.
    """
    for i in range(12):
        index.ensure_model("alt")
        index.record("alt", "retain", "request",
                     OK if i % 3 == 0 else "http-598",
                     61_000.0 if i % 3 == 0 else 135_000.0)
    index.ensure_model("fast")
    index.record("fast", "retain", "request", OK, 5_000.0)
    router, t = make_router(index)
    s = index.score("alt", "retain")
    assert s.success_rate < router.cfg.min_success_rate       # the real signal
    assert router.ranked(["alt", "fast"], "retain") == ["fast"]  # EXCLUDED


def test_occasional_overload_is_not_a_verdict(index):
    """The other half of the 2026-09-13 correction.

    A model that mostly works but catches provider overload now and then must
    stay dialable: overload is already charged once, as a breaker cooldown
    (30s -> 300s). Charging it a second time through a 24h scoring window is
    what collapsed the lanes. gemma's live shape the day after the incident —
    0.82 success, 40s when it works — is this test.
    """
    index.ensure_model("flaky")
    for i in range(20):
        ok = i % 7 != 0                       # ~0.86 success
        index.record("flaky", "retain", "request",
                     OK if ok else "http-598",
                     40_000.0 if ok else 135_000.0)
    router, t = make_router(index)
    s = index.score("flaky", "retain")
    assert s.success_rate > router.cfg.min_success_rate
    assert s.p95_all_ms > router.cfg.latency_ceiling_ms("retain")  # worst case is huge
    assert router.eligible("flaky", "retain") is True             # ...and irrelevant


def test_fast_model_with_cheap_failures_stays_eligible(index):
    """The floor charges failures at their REAL cost. A model that fails fast
    (rejects, quick 5xx) pays nothing extra over its success latency."""
    for i in range(10):
        index.ensure_model("quick-fail")
        index.record("quick-fail", "retain", "request",
                     OK if i % 10 < 9 else "http-500",
                     8_000.0 if i % 10 < 9 else 12_000.0)
    router, t = make_router(index)
    assert router.ranked(["quick-fail"], "retain") == ["quick-fail"]


def test_latency_ceiling_tracks_the_op_class_request_budget(index):
    """The ceiling must be derived from the budget the op_class actually gets,
    not from the scalar default.

    Measured 2026-09-05 on the live mesh: auto/reflect ranked [] and returned
    503 for 280s while its four best models were serving. reflect carries
    request_timeout_s_by_op_class=135s, but eligibility floored every candidate
    at the scalar 75s ceiling tuned for the OLD 90s timeout — muse-glimmer-30b
    (sr 1.00, p95 80.5s), gpt-oss-20b (0.95, 80.3s), laguna-xs-2.1 (0.90,
    76.4s) and nemotron-3-ultra (0.70, 102.4s) were all rejected as too slow
    for a budget they fit inside. Raising the per-op_class timeout without
    raising the matching ceiling silently un-ranks exactly the slow-but-correct
    models the raise was meant to keep.
    """
    for _ in range(6):
        index.ensure_model("slow")
        # 80.5s: over the 75s scalar ceiling, well under reflect's 135s budget.
        index.record("slow", "reflect", "request", OK, 80_500.0)
    router, t = make_router(index)
    assert router.ranked(["slow"], "reflect") == ["slow"]


def test_latency_ceiling_still_bounds_two_attempts_per_op_class(index):
    """Derived does not mean unbounded: an op_class ceiling must still leave a
    real second attempt inside total_budget_s, which is the whole reason the
    floor exists."""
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
    """app.py builds the live router as RouterConfig(**CFG["router"]), so
    config.py DEFAULTS WIN at runtime. A differing dataclass default is dead
    code that reads as truth — probe_timeout_s drifted 45 vs 30 unnoticed
    until 2026-08-10. Every shared key must agree in both files, and every
    RouterConfig field must EXIST in DEFAULTS (else RouterConfig(**CFG) would
    not even construct with a future field).
    """
    import dataclasses

    from model_mesh.config import DEFAULTS
    rc = RouterConfig()
    drift = {
        k: (v, getattr(rc, k))
        for k, v in DEFAULTS["router"].items()
        if hasattr(rc, k) and getattr(rc, k) != v
    }
    assert not drift, f"config.py vs RouterConfig drift: {drift}"
    missing_in_cfg = (
        {f.name for f in dataclasses.fields(RouterConfig)}
        - set(DEFAULTS["router"].keys())
    )
    assert not missing_in_cfg, (
        f"RouterConfig fields absent from DEFAULTS['router']: {missing_in_cfg}"
    )


def test_budget_fits_three_full_price_timeouts(index):
    """The binding constraint on a cascade must be TIME, not attempt count.

    2026-08-10: request_timeout_s=120 with total_budget_s=240 meant a timeout
    (which burns the whole per-attempt timeout — measured median 120.1s) fit
    only TWICE, so the 3rd of max_attempts=3 was always 'skipped-budget'.
    max_attempts was unreachable in the worst case, i.e. the knob that looked
    like the failover depth was not the one controlling it.
    """
    cfg = RouterConfig()
    assert 3 * cfg.request_timeout_s < cfg.total_budget_s, (
        "budget must fit >=3 full-price timeouts so failover depth is real"
    )
    # And the count must not become the new binding constraint.
    assert cfg.max_attempts > cfg.total_budget_s / cfg.request_timeout_s, (
        "max_attempts must exceed what the budget can fund, so TIME ends a "
        "cascade rather than an arbitrary count"
    )


def test_cheap_rejects_do_not_exhaust_the_cascade(index):
    """A deterministic 4xx costs ~0.26s. A run of them must not end a cascade
    while the budget is essentially untouched — with max_attempts=3 three cheap
    rejects burned <1s and still gave up."""
    script: dict[str, list[tuple[int, dict]]] = {
        f"m{i}": [(400, {"detail": "bad payload"})] for i in range(1, 8)
    }
    script["m8"] = [(200, {"choices": [{"message": {"content": '{"facts": ["ok"]}'}}]})]
    router, t = make_router(index, script)
    res = router.route([f"m{i}" for i in range(1, 9)], {"messages": []}, "retain")
    assert res.ok and res.model_id == "m8", (
        f"cascade gave up after {len(res.attempts)} cheap rejects"
    )


def test_cascade_respects_total_budget(index):
    """3 x 120s = 360s overran hindsight's own 300s retain timeout, so the
    client abandoned mid-cascade and failover never completed."""
    def slow_transport(url, body, headers, timeout):
        time.sleep(0.05)
        return 500, {}
    r = Router(index, "http://up/v1", "k",
               RouterConfig(max_attempts=5, total_budget_s=0.12),
               transport=slow_transport)
    res = r.route(["m1", "m2", "m3", "m4", "m5"], {"messages": []}, "retain")
    assert not res.ok
    assert any(a.status == "skipped-budget" for a in res.attempts)
    assert len(res.attempts) < 5          # stopped early, did not burn all 5


def test_per_attempt_timeout_shrinks_to_remaining_budget(index):
    """The per-attempt grant never exceeds what is left of the budget.

    The budget here is 60s rather than the original 10s: `min_useful_dial_s`
    (12s) now stops the cascade from issuing a dial it cannot finish, so a 10s
    total budget sits entirely below the floor and nothing would be attempted
    at all. That behaviour is pinned separately in test_starved_dial.py; this
    test is about the SHRINKING, which needs at least one affordable dial.
    """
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
    # The point of the test: later attempts get LESS than the first, because
    # each dial consumes the shared budget.
    assert seen == sorted(seen, reverse=True), seen


# --- credential-loss recovery (brick-class bug) ------------------------------

def test_keyless_start_does_not_permanently_brick_every_model(index):
    """auth used to be TERMINAL, and breaker state persists in SQLite. One
    daemon start with a missing key (launchctl setenv does not survive a machine
    restart) marked every model 'auth' forever: ranked() returned [] even after
    a good key was restored, and restarting never healed it."""
    keyless = Router(index, "http://up/v1", "",
                     RouterConfig(auth_cooldown_s=0.01),
                     transport=lambda u, b, h, t: (401, {"error": "unauthorized"}))
    keyless.route(["m1", "m2", "m3"], {"messages": []}, "retain")
    assert all(index.breaker_get(m)["state"] == "auth" for m in ("m1", "m2", "m3"))

    time.sleep(0.02)                       # auth cooldown expires
    fixed, _ = make_router(index)          # same DB, working transport
    assert fixed.ranked(["m1", "m2", "m3"], "retain") != []
    assert fixed.route(["m1"], {"messages": []}, "retain").ok


def test_auth_is_skipped_while_cooling(index):
    r = Router(index, "http://up/v1", "", RouterConfig(auth_cooldown_s=300.0),
               transport=lambda u, b, h, t: (401, {}))
    r.route(["m1"], {"messages": []}, "retain")
    assert r.ranked(["m1"], "retain") == []      # not retried immediately


def test_reprobe_arm_reconsiders_auth_models(index):
    """A restored credential is exactly the stale-state case the re-probe arm
    exists for, so 'auth' must not be excluded there."""
    index.breaker_set("m1", state="auth", cooldown_until=time.time() + 9999)
    r, t = make_router(index)
    res = r.route(["m1"], {"messages": []}, "retain", probe_messages=PROBE)
    assert res.ok and res.reprobed


def test_api_key_read_at_call_time(index):
    """Cached-at-import key ignored a credential fixed after startup."""
    box = {"k": ""}
    seen = []

    def capture(url, body, headers, timeout):
        seen.append(headers["Authorization"])
        return 200, {"choices": [{"message": {"content": '{"facts":["x"]}'}}]}
    r = Router(index, "http://up/v1", lambda: box["k"], RouterConfig(),
               transport=capture)
    r.route(["m1"], {"messages": []}, "retain")
    box["k"] = "LATER-KEY"                       # fixed without a restart
    r.route(["m1"], {"messages": []}, "retain")
    assert seen == ["Bearer ", "Bearer LATER-KEY"]


def test_resolve_api_key_falls_back_to_file(tmp_path, monkeypatch):
    from model_mesh.config import resolve_api_key
    f = tmp_path / ".env"
    f.write_text('OTHER=1\nNVIDIA_API_KEY="file-key"\n')
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert resolve_api_key("NVIDIA_API_KEY", f) == "file-key"
    monkeypatch.setenv("NVIDIA_API_KEY", "env-key")
    assert resolve_api_key("NVIDIA_API_KEY", f) == "env-key"   # env wins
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
    """A 4xx must surface the upstream's REASON, not just the status code.

    2026-08-07: nemotron-super-49b returned http-400 on every retain while
    succeeding on consolidation. mesh.db recorded the status but not the body,
    so root-causing it (strict json_schema unsupported -> "Already borrowed")
    required a standalone repro script. The router had no logger at all.
    """
    r, _ = make_router(index, {"m1": [(400, {"error": "Already borrowed"})]})
    with caplog.at_level("WARNING", logger="model_mesh.router"):
        r.route(["m1", "m2"], {"messages": [{"content": "hi"}]}, "retain")
    rec = [x for x in caplog.records if "reject" in x.getMessage()]
    assert rec, "a 4xx rejection produced no log line"
    msg = rec[0].getMessage()
    assert "Already borrowed" in msg, f"upstream reason not logged: {msg}"
    assert "op_class=retain" in msg and "m1" in msg


def test_transient_failure_is_logged(index, caplog):
    """Same for 5xx/timeout: silent transients hid the wedge for hours."""
    r, _ = make_router(index, {"m1": [(503, {"error": "overloaded"})]})
    with caplog.at_level("WARNING", logger="model_mesh.router"):
        r.route(["m1", "m2"], {"messages": [{"content": "hi"}]}, "retain")
    rec = [x for x in caplog.records if "transient" in x.getMessage()]
    assert rec, "a transient failure produced no log line"
    assert "overloaded" in rec[0].getMessage()


# --- fidelity gate ------------------------------------------------------------
# Audit 2026-08-24: check_fidelity ran only inside probe_verdict, while _call
# recorded every upstream 200 as `ok` BEFORE any check. A prose-leaking model
# therefore accrued success_rate=1.0, topped the ranking on quality tier, and
# served real memory traffic output hindsight cannot parse.

BAD_200 = (200, {"choices": [{"message": {"content": "Sure! Here are the facts:"}}]})

def test_fidelity_fail_is_recorded_not_ok(index):
    """A 200 that violates the JSON contract must never write an `ok` sample:
    that taught the ranking the worst-behaved model was the best one."""
    index.ensure_model("m1")
    router, _ = make_router(index, {"m1": [BAD_200]})
    res = router.route(["m1"], {"messages": []}, "retain")
    s = index.score("m1", "retain")
    assert s is not None and s.n == 1 and s.success_rate == 0.0, vars(s)
    # Known-unparseable output is never returned as success: with no other
    # candidate left, the client gets the 503 evidence path instead.
    assert not res.ok and res.response is None
    assert res.attempts[0].status == "fidelity-fail"


def test_fidelity_fail_cascades_instead_of_serving_prose(index):
    """A prose-leaking model must not END a cascade: the next candidate can
    still serve parseable output. Names chosen so the leaker sorts FIRST —
    ranked() breaks exact ties alphabetically, and a 'leak'/'good' pair let
    the good model win attempt one, testing nothing."""
    script = {
        "a-leak": [BAD_200],
        "b-good": [(200, {"choices": [
            {"message": {"content": '{"facts": ["x"]}'}}]})],
    }
    router, _ = make_router(index, script)
    res = router.route(["a-leak", "b-good"], {"messages": []}, "retain",
                       probe_messages=PROBE)
    assert res.ok and res.model_id == "b-good", (
        f"a fidelity failure ended the cascade: {[vars(a) for a in res.attempts]}"
    )
    assert [a.status for a in res.attempts] == ["fidelity-fail", "ok"]


def test_two_consecutive_fidelity_fails_drop_model_from_ranking(index):
    """Two consecutive contract violations arm the fidelity cooldown: the model
    leaves ranked order until the cooldown expires or a success intervenes.
    (Duration and decay are pinned in test_fidelity_cooldown.py.)"""
    index.ensure_model("m-bad")
    index.ensure_model("m-alt")
    script = {"m-bad": [BAD_200] * 3}
    router, t = make_router(index, script)
    router.route(["m-bad"], {"messages": []}, "retain")   # strike 1
    router.route(["m-bad"], {"messages": []}, "retain")   # strike 2
    assert router.ranked(["m-bad", "m-alt"], "retain") == ["m-alt"]
    # Recovery has two layers and both are real: ONE success clears the
    # fidelity COOLDOWN (read from the index, so any writer's success counts),
    # and the ordinary success-rate floors re-admit the model once its
    # measured rate earns it back.
    index.ensure_model("m-bad")
    index.record("m-bad", "retain", "probe", OK, 900.0)
    for _ in range(2):
        index.ensure_model("m-bad")
        index.record("m-bad", "retain", "probe", OK, 900.0)
    assert "m-bad" in router.ranked(["m-bad", "m-alt"], "retain")


def test_one_fidelity_fail_does_not_exile_a_model(index):
    """A violation can be stochastic; ONE strike must not drop a model that
    the cascade then absorbed anyway. The second unrebutted one does."""
    script = {"m1": [BAD_200]}
    router, _ = make_router(index, script)
    router.route(["m1"], {"messages": []}, "retain")
    assert router.ranked(["m1"], "retain") == ["m1"]


def test_probe_verdict_reports_rejected_for_fidelity_fail(index):
    """Discovery consumes verdicts: a gated fidelity fail is a capability
    signal (same family as http reject), never `busy` — busy models get
    retried next pass; rejected pairs settle until their evidence goes stale.
    The sample is recorded by dial() either way, so the router's fidelity
    cooldown gates the pair without any extra discovery logic."""
    script = {"m1": [BAD_200]}
    r, _ = make_router(index, script)
    verdict, detail = r.probe_verdict("m1", "retain", PROBE)
    assert verdict == "rejected", (verdict, detail)
    assert "fidelity" in detail


# --- re-probe arm reporting -----------------------------------------------------


def test_reprobed_false_when_budget_exhausts_before_any_probe(index):
    """`reprobed` used to be set True speculatively BEFORE the re-probe arm
    ran, so a budget exhausted by the main loop reported a live re-probe that
    never happened. The flag must mean a probe RAN."""
    r = Router(index, "http://up/v1", "k",
               RouterConfig(total_budget_s=0.05, request_timeout_s=0.04,
                            probe_timeout_s=45.0),
               transport=lambda u, b, h, t: (time.sleep(t), (500, {}))[1])
    res = r.route(["m1", "m2"], {"messages": []}, "retain",
                  probe_messages=PROBE)
    assert not res.ok and res.reprobed is False


def test_reprobed_true_only_after_a_probe_ran(index):
    """Total miss + a probe that actually ran + success on the retry: the one
    shape where the flag is True."""
    script = {"m1": [(500, {})], "m2": [(500, {})]}
    router, _ = make_router(index, script)
    res = router.route(["m1", "m2"], {"messages": []}, "retain",
                       probe_messages=PROBE)
    assert res.ok and res.reprobed is True


# --- last-resort sweep arm ---------------------------------------------------

def test_sweep_reaches_ineligible_when_floors_exclude_everything(index):
    """Whole-pool episode shape (live-caught 2026-08-24): every candidate
    fails its floors, ranked() returns [], and the request died in 11ms with
    ZERO dials. The sweep's universe must be the full candidate list, not
    just the ranked tail — trying beats refusing when everything is already
    measured bad."""
    # 4 all-fail samples each => below min_success_rate floor at
    # min_samples_for_floor => ineligible for retain => ranked() == [].
    for m in ("m1", "m2", "m3"):
        index.ensure_model(m)
        for _ in range(4):
            index.record(m, "retain", "probe", "http-500", 1000.0)
    ok_body = {"choices": [{"message": {"content": '{"facts": ["x"]}'}}],
               "model": "m1"}
    script = {
        # Every probe busy (else the re-probe arm rescues first); m1's sweep
        # dial then pops the 200 and the SWEEP is the rescuer.
        "m1": [(500, {}), (200, ok_body)],
        "m2": [(500, {})],
        "m3": [(500, {})],
    }
    router, t = make_router(index, script)
    res = router.route(["m1", "m2", "m3"], {"messages": []}, "retain",
                       probe_messages=PROBE)
    assert res.ok and res.model_id == "m1" and res.swept
    assert t.calls.count("m1") == 2      # probe(busy) + sweep dial(ok)


def test_sweep_reaches_candidates_beyond_max_attempts(index):
    """2026-08-24 episode: 26-model pool, every ranked candidate failing. The
    main loop dials only ranked[:max_attempts]; ranks beyond it are never
    DIALED directly (the re-probe arm probe-gates them). The sweep must dial
    into that untouched range — here every model the first two arms can reach
    fails, and the rescue sits at the very back of the queue."""
    # 10 candidates; first max_attempts=3 all fail; the six middle models
    # fail too (re-probe arm would rescue h1 otherwise); z-reserve healthy.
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
    # Every failure dialed exactly once: no retry storm.
    for m in ("c1", "c2", "c3"):
        assert t.calls.count(m) == 1


def test_sweep_runs_after_full_reprobe_miss(index):
    """Order guarantee: reprobe runs (a-arm1 probe passes) AND misses (its
    re-dial fails), b-probe-busy fails everywhere it is touched, and only the
    sweep reaches d-sweep beyond max_attempts."""
    ok_body = {"choices": [{"message": {"content": '{"facts": ["x"]}'}}],
               "model": "a-arm1"}
    script = {
        # main dial fail -> probe pass -> re-dial fail: reprobe ran and missed.
        "a-arm1": [(500, {}), (200, ok_body), (500, {})],
        # probe busy, sweep dial ALSO fails -> swept past.
        # (pop order: main, probe, sweep-dial)
        "b-probe-busy": [(500, {}), (500, {}), (500, {})],
        # d-sweep unscripted EXCEPT its probe: script probe-busy so the
        # re-probe arm passes it over; the sweep dial then hits the default
        # 200 and the SWEEP is the rescuer.
        "d-sweep": [(500, {})],
    }
    router, t = make_router(index, script, max_attempts=1, reprobe_top_n=4)
    res = router.route(["a-arm1", "b-probe-busy", "d-sweep"],
                       {"messages": []}, "retain", probe_messages=PROBE)
    assert res.ok and res.model_id == "d-sweep"
    assert res.swept
    assert t.calls.count("a-arm1") == 3      # main + probe + re-dial
    # b sits beyond max_attempts=1: no main dial, just probe + sweep dial.
    assert t.calls.count("b-probe-busy") == 2
    assert t.calls.count("d-sweep") == 2     # probe(busy) + sweep dial(ok)


def test_sweep_dedupes_against_reprobe_dials(index):
    """A model the re-probe arm already re-dialed sits inside the sweep's
    slice (ranks >= max_attempts, reprobe_top_n > max_attempts) and must NOT
    be dialed a third time. One retry is the stale-state rescue; two is a
    retry storm."""
    ok_b = {"choices": [{"message": {"content": '{"facts": ["x"]}'}}],
            "model": "b-mid"}
    script = {
        # rank 0: main fail, probe pass, re-dial fail.
        "a-head": [(500, {}),
                   (200, {**ok_b, "model": "a-head"}),
                   (500, {})],
        # ranks 1-2: probe pass, re-dial fail -> redialed by reprobe arm.
        "b-mid": [(200, ok_b), (500, {})],
        "c-mid": [(200, {**ok_b, "model": "c-mid"}), (500, {})],
        # rank 3 (e-tail): unscripted -> its probe would pass and hand it to
        # the re-probe arm before any sweep; script probe-busy so ONLY the
        # sweep can reach it (sweep dial then hits default 200).
        "e-tail": [(500, {})],
    }
    router, t = make_router(index, script,
                            max_attempts=1, reprobe_top_n=4)
    res = router.route(["a-head", "b-mid", "c-mid", "e-tail"],
                       {"messages": []}, "retain", probe_messages=PROBE)
    assert res.ok and res.model_id == "e-tail" and res.swept
    # reprobed is False here BY DESIGN: the flag means "rescued by the
    # re-probe arm". This request was rescued by the sweep.
    assert t.calls.count("a-head") == 3    # main + probe + one re-dial
    assert t.calls.count("b-mid") == 2     # probe + ONE re-dial, not three
    assert t.calls.count("c-mid") == 2
    assert t.calls.count("e-tail") == 2    # probe(busy) + sweep dial(ok)


def test_sweep_skips_gone_models(index):
    """The sweep's gone-check guards a RACE: a model marked gone by a
    concurrent request AFTER our ranking was computed still sits in `order`
    and must not be swept. a-marker (rank 0) fails and marks z-late gone
    mid-request; both later arms must pass over the freshly-dead ghost."""
    index.ensure_model("a-marker")
    index.ensure_model("z-late")

    def transport(url, body, headers, timeout):
        if body["model"] == "a-marker":
            # Concurrent discovery retires z-late after our ranking.
            index.mark_gone("z-late", "http-404")
        return 500, {}
    r = Router(index, "http://up/v1", "k", RouterConfig(
        max_attempts=1, reprobe_top_n=4), transport=transport)
    res = r.route(["a-marker", "z-late"], {"messages": []}, "retain",
                  probe_messages=PROBE)
    assert not res.ok          # nothing healthy remains; ghost must NOT serve
    # z-late: zero attempts anywhere — skipped by re-probe AND sweep.
    assert not [a for a in res.attempts if a.model_id == "z-late"]


def test_sweep_respects_budget(index):
    """Budget exhausted before the sweep starts -> no sweep dials, honest
    skipped-budget attempts."""
    r = Router(index, "http://up/v1", "k",
               RouterConfig(total_budget_s=0.05, request_timeout_s=0.04),
               transport=lambda u, b, h, t: (time.sleep(t), (500, {}))[1])
    cands = [f"m{i}" for i in range(12)]
    res = r.route(cands, {"messages": []}, "retain", probe_messages=None)
    assert not res.ok
    dial_statuses = [a.status for a in res.attempts if a.status != "skipped-budget"]
    assert all(s != OK for s in dial_statuses)



def test_sweep_skips_models_in_open_breaker_cooldown(index):
    """A model whose breaker is open and still cooling down must not be swept:
    re-dialing it re-fails it every request and never lets the ladder climb."""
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
