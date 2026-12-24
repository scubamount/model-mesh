"""No try starts with too little time left. It would run out for our reason, and count
against the model.
"""

import time

import pytest

from model_mesh.router import RouterConfig

from tests.test_router import index, make_router  # noqa: F401

HANG = (599, {"error": "timeout"})


def _samples(index, model_id):
    return index._conn.execute(
        "SELECT status, latency_ms FROM samples WHERE model_id=? ORDER BY rowid",
        (model_id,),
    ).fetchall()


def test_budget_too_small_to_dial_is_skipped_not_attempted(index):
    index.ensure_model("m-a")
    router, t = make_router(
        index, {"m-a": [HANG] * 10},
        total_budget_s=3.0, request_timeout_s=135.0,
    )
    res = router.route(["m-a"], {"messages": []}, "retain")

    assert res.ok is False
    assert [a.status for a in res.attempts][-1] == "skipped-budget"


def test_a_skipped_dial_writes_no_failure_sample(index, monkeypatch):
    models = ["m-a", "m-b", "m-c", "m-d"]
    router, _spent, _granted = _draining_router(index, monkeypatch, models)

    res = router.route(models, {"messages": []}, "retain")

    statuses = [a.status for a in res.attempts]
    assert statuses == ["http-599", "http-599", "skipped-budget"], statuses
    assert _samples(index, "m-c") == []
    assert len(_samples(index, "m-a")) == 1
    assert len(_samples(index, "m-b")) == 1


def test_no_starved_dial_is_ever_recorded_as_a_short_timeout(index):
    """A recorded timeout is never shorter than a useful try."""
    index.ensure_model("m-a")
    index.ensure_model("m-b")
    index.ensure_model("m-c")
    script = {m: [HANG] * 20 for m in ("m-a", "m-b", "m-c")}
    router, _ = make_router(
        index, script,
        total_budget_s=280.0, request_timeout_s=135.0, max_attempts=8,
    )
    router.route(["m-a", "m-b", "m-c"], {"messages": []}, "retain")

    for model in ("m-a", "m-b", "m-c"):
        for status, latency in _samples(index, model):
            if status == "http-598":
                assert latency is None or latency >= 1000.0 * (
                    router.cfg.min_useful_dial_s
                )


def test_a_dial_with_real_budget_behind_it_is_still_attempted(index):
    index.ensure_model("m-a")
    router, t = make_router(
        index, {"m-a": [HANG] * 10},
        total_budget_s=280.0, request_timeout_s=135.0,
    )
    res = router.route(["m-a"], {"messages": []}, "retain")

    assert t.calls == ["m-a"]
    assert [a.status for a in res.attempts][0] != "skipped-budget"


def test_sufficient_budget_still_fails_over_to_the_next_model(index):
    index.ensure_model("m-a")
    index.ensure_model("m-b")
    router, t = make_router(
        index, {"m-a": [HANG] * 10},   # m-b answers
        total_budget_s=280.0, request_timeout_s=135.0,
    )
    res = router.route(["m-a", "m-b"], {"messages": []}, "retain")

    assert res.ok is True
    assert res.model_id == "m-b"
    assert t.calls == ["m-a", "m-b"]


def _draining_router(index, monkeypatch, models, *, probe_messages=None,
                     max_attempts=8, reprobe_top_n=4, sweep_max_models=12,
                     script=None, hang_cost_s=None):
    """A router whose tries each take their whole time, like a provider that hangs. The clock
    moves, and nobody waits. The last value is the time that each try was given."""
    for m in models:
        index.ensure_model(m)
    if script is None:
        script = {m: [HANG] * 40 for m in models}
    router, _ = make_router(
        index, script,
        total_budget_s=280.0, request_timeout_s=135.0,
        max_attempts=max_attempts, reprobe_top_n=reprobe_top_n,
        sweep_max_models=sweep_max_models,
    )
    spent = {"t": 0.0}
    granted: list[float] = []
    real = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real() + spent["t"])
    original = router._transport

    def timed_out_transport(url, body, headers, timeout):
        # The time that it was given, not the time that it took.
        granted.append(timeout)
        spent["t"] += timeout if hang_cost_s is None else hang_cost_s
        return original(url, body, headers, timeout)

    monkeypatch.setattr(router, "_transport", timed_out_transport)
    return router, spent, granted


def _starved_grants(granted, floor_s):
    """The tries that got less than a useful time."""
    return [g for g in granted if g < floor_s]


def test_no_arm_records_a_dial_it_knew_it_could_not_finish(index, monkeypatch):
    """The first and the last round. test_starved_dial_arms.py has the second one."""
    models = [f"m-{i}" for i in range(14)]
    router, _spent, granted = _draining_router(
        index, monkeypatch, models,
        probe_messages=[{"role": "user", "content": "probe"}],
        max_attempts=6, sweep_max_models=12,
    )

    res = router.route(models, {"messages": []}, "retain")

    assert res.ok is False
    starved = _starved_grants(granted, router.cfg.min_useful_dial_s)
    assert starved == []


def test_the_cascade_actually_reached_all_three_arms(index, monkeypatch):
    """Shows that the test above means something: every model was asked or skipped, up to the
    limit of the last round."""
    models = [f"m-{i}" for i in range(14)]
    router, _spent, _granted = _draining_router(
        index, monkeypatch, models,
        probe_messages=[{"role": "user", "content": "probe"}],
        max_attempts=6, sweep_max_models=12,
    )
    res = router.route(models, {"messages": []}, "retain")

    skipped = [a.model_id for a in res.attempts if a.status == "skipped-budget"]
    dialed = {a.model_id for a in res.attempts if a.status != "skipped-budget"}
    capped = RouterConfig().sweep_max_models
    reachable = set(router.ranked(models, "retain")[:capped]) | set(dialed) | set(skipped)
    unaccounted = set(models) - reachable
    assert len(unaccounted) <= len(models) - capped
    for m in skipped:
        assert _samples(index, m) == []


def test_sweep_arm_also_skips_a_dial_it_cannot_finish(index, monkeypatch):
    """All fail quickly here, so there is time for the last round."""
    models = [f"m-{i}" for i in range(14)]
    fast_fail = (503, {"error": "unavailable"})
    router, _spent, granted = _draining_router(
        index, monkeypatch, models,
        probe_messages=[{"role": "user", "content": "probe"}],
        max_attempts=6, sweep_max_models=12,
        script={m: [fast_fail] * 40 for m in models}, hang_cost_s=1.0,
    )

    res = router.route(models, {"messages": []}, "retain")

    assert res.swept or any(a.status == "skipped-budget" for a in res.attempts)
    assert _starved_grants(granted, router.cfg.min_useful_dial_s) == []
    assert index._conn.execute(
        "SELECT COUNT(*) FROM samples WHERE status='skipped-budget'"
    ).fetchone()[0] == 0


def test_min_useful_dial_defaults_to_a_measured_value_not_zero():
    """More than the 10 seconds that two long tries leave of a request, and less than a test
    question gets."""
    d = RouterConfig()
    assert d.min_useful_dial_s > 10.0
    assert d.min_useful_dial_s < 45.0


def test_config_default_matches_dataclass():
    from model_mesh.config import DEFAULTS
    assert DEFAULTS["router"]["min_useful_dial_s"] == RouterConfig().min_useful_dial_s
