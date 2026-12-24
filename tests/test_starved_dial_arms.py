"""The rule of test_starved_dial.py, with one test for each place that looks at the time."""

import json
import time

import pytest

from model_mesh.index import Index, OK
from model_mesh.router import Router, RouterConfig

from tests.test_router import index  # noqa: F401
from tests.test_router import make_router


@pytest.fixture(autouse=True)
def _restore_clock():
    """The tests replace time.monotonic. This puts it back."""
    real = time.monotonic
    yield
    time.monotonic = real


HANG = (599, {"error": "timeout"})

# An answer that the retain lane accepts.
PROBE_OK = (200, {"choices": [{"message": {"content": json.dumps({"facts": ["x"]})}}]})

PROBE_MSGS = [{"role": "user", "content": "probe"}]


def test_reprobe_arm_probe_guard_blocks_a_probe_it_cannot_finish(index):
    """The test questions use up their share of the time, until the next one does not fit."""
    models = [f"m-{i}" for i in range(10)]
    for m in models:
        index.ensure_model(m)
    # With other costs, the second round has too much time or none at all.
    router, calls = _scripted(index, models, max_attempts=2,
                              dial_cost=130.0, probe_cost=2.0)

    router.route(models, {"messages": []}, "retain", probe_messages=PROBE_MSGS)

    assert any(k == "probe" for _, k, _ in calls)
    floor = router.cfg.min_useful_dial_s
    starved = [(m, k, g) for m, k, g in calls if k == "probe" and g < floor]
    assert not starved


def test_reprobe_retry_arm_blocks_a_dial_it_cannot_finish(index):
    """A model passes the test question, but there is no time left to ask it."""
    models = [f"m-{i}" for i in range(10)]
    for m in models:
        index.ensure_model(m)
    router, calls = _scripted(index, models, max_attempts=2,
                              dial_cost=130.0, probe_cost=15.0)

    res = router.route(models, {"messages": []}, "retain",
                       probe_messages=PROBE_MSGS)

    assert any(k == "probe" for _, k, _ in calls)
    # These words come from the check before the request. The one before the test question
    # begins with "re-probe budget".
    details = [a.detail or "" for a in res.attempts
               if a.status == "skipped-budget"]
    assert any(d.startswith("remaining budget") for d in details)
    floor = router.cfg.min_useful_dial_s
    starved = [(m, k, g) for m, k, g in calls if g < floor]
    assert not starved


def test_reprobe_retry_loop_actually_executes(index):
    """Shows that the second round asks the models that pass."""
    models = [f"m-{i}" for i in range(10)]
    for m in models:
        index.ensure_model(m)
    router, calls = _scripted(index, models, max_attempts=2,
                              dial_cost=130.0, probe_cost=2.0)

    router.route(models, {"messages": []}, "retain", probe_messages=PROBE_MSGS)

    probed = {m for m, k, _ in calls if k == "probe"}
    assert len(probed) >= 2
    retried = [m for m, k, _ in calls if k == "request" and m in probed]
    assert retried


def test_sweep_continues_past_the_first_unaffordable_model(index):
    """Each model that is not asked for lack of time is named, not only the first."""
    models = [f"m-{i}" for i in range(14)]
    for m in models:
        index.ensure_model(m)
    router, _ = _scripted(index, models, max_attempts=4)

    res = router.route(models, {"messages": []}, "retain")

    skipped = [a.model_id for a in res.attempts
               if a.status == "skipped-budget"]
    assert len(skipped) >= 3


def test_dial_uses_the_grant_the_caller_checked(index):
    """The time that was checked is the time that is given. Here 40 seconds pass between the
    two. The request has less time than the limit of one try, or that limit would hide the
    difference."""
    models = ["m-a", "m-b", "m-c"]
    for m in models:
        index.ensure_model(m)

    grants: list[float] = []
    real_monotonic = time.monotonic
    state = {"n": 0, "jumped": False}

    def clock_with_a_gap():
        # 1: the deadline. 2: the check. 3: where a second look would be.
        state["n"] += 1
        if state["n"] == 3 and not state["jumped"]:
            state["jumped"] = True
            return real_monotonic() + 40.0
        return real_monotonic()

    def transport(url, body, headers, timeout):
        grants.append(timeout)
        return HANG

    router = Router(
        index, "http://up/v1", "k",
        RouterConfig(total_budget_s=50.0, request_timeout_s=135.0,
                     max_attempts=2, sweep_max_models=12),
        transport=transport,
    )
    time.monotonic = clock_with_a_gap
    try:
        router.route(models, {"messages": []}, "retain")
    finally:
        time.monotonic = real_monotonic

    assert grants
    floor = router.cfg.min_useful_dial_s
    starved = [g for g in grants if g < floor]
    assert not starved


def test_cooldown_is_cleared_by_a_success_recorded_outside_the_router(index):
    """A success ends the rest, whoever recorded it."""
    model, op = "m-a", "retain"
    index.ensure_model(model)
    router = Router(index, "http://up/v1", "k", RouterConfig(),
                    transport=lambda u, b, h, t: (500, {}))

    router._fidelity_fail(model, op)
    router._fidelity_fail(model, op)
    assert router.eligible(model, op) is False

    index.record(model, op, "probe", OK, 120.0)
    assert router.eligible(model, op) is True


def _scripted(index, models, *, probe_passes=True, max_attempts=2,
              dial_cost=None, budget=280.0, probe_cost=None):
    """A router whose requests all hang, while the test questions pass or hang. Each takes as
    long as the test says, or its whole time. The second value lists the calls: model, kind,
    seconds that it was given. A test question is known by its max_tokens."""
    router, _ = make_router(
        index, {m: [HANG] * 40 for m in models},
        total_budget_s=budget, request_timeout_s=135.0,
        max_attempts=max_attempts, sweep_max_models=12, reprobe_top_n=4,
    )
    calls: list[tuple[str, str, float]] = []
    spent = {"t": 0.0}
    real_monotonic = time.monotonic

    def transport(url, body, headers, timeout):
        is_probe = body.get("max_tokens") == 4096
        kind = "probe" if is_probe else "request"
        calls.append((body["model"], kind, round(timeout, 1)))
        cost = probe_cost if is_probe else dial_cost
        spent["t"] += timeout if cost is None else cost
        if is_probe and not probe_passes:
            return HANG
        return PROBE_OK if is_probe else HANG

    router._transport = transport
    time.monotonic = lambda: real_monotonic() + spent["t"]
    # A test that wants time to pass adds to this.
    router._virtual_clock = spent
    return router, calls
