"""Issue 1: a model that is listed and looks healthy, but hangs.

A hang costs the caller the whole time limit of one try. These tests count the
seconds each caller waits, with the shipped limits and a clock that jumps.
"""

from __future__ import annotations

import pytest

from model_mesh.index import OK, Index
from model_mesh.router import Router, RouterConfig

BIG, SMALL = "vendor/large-120b", "vendor/small-8b"
ANSWER = {"choices": [{"message": {"content": "hello"}}]}


class Clock:
    """Stands in for the time module inside the router."""

    def __init__(self):
        self.now = 1_000_000.0

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture()
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr("model_mesh.router.time", c)
    return c


def _router(tmp_path, clock, hangs, models=(BIG, SMALL), **cfg):
    """A router whose models all have a good record. hangs(model, i) says
    whether try number i of that model runs into its time limit."""
    index = Index(tmp_path / "slow.db")
    for model in models:
        index.ensure_model(model)
        for _ in range(20):
            index.record(model, "chat", "request", OK, 2000.0)
    tries = dict.fromkeys(models, 0)

    def transport(url, body, headers, timeout):
        model = body["model"]
        tries[model] += 1
        if hangs(model, tries[model]):
            clock.sleep(timeout)
            return 598, {"error": "TimeoutError: The read operation timed out"}
        return 200, ANSWER

    return Router(index, "http://up/v1", "k", RouterConfig(**cfg), transport=transport)


def _waits(router, clock, n, models=(BIG, SMALL)):
    """Seconds each of n callers waits, one after the other."""
    waits = []
    for _ in range(n):
        start = clock.now
        assert router.route(list(models), {"messages": []}, "chat").ok
        waits.append(clock.now - start)
    return waits


def test_a_good_model_that_starts_to_hang_costs_one_caller_the_wait(tmp_path, clock):
    router = _router(tmp_path, clock, lambda m, i: m == BIG)
    assert _waits(router, clock, 10) == [90.0] + [0.0] * 9


def test_a_model_that_hangs_every_second_time_is_left_out_too(tmp_path, clock):
    """It never fails three times in a row, and its success rate passes every
    floor."""
    router = _router(tmp_path, clock, lambda m, i: m == BIG and i % 2 == 1)
    assert _waits(router, clock, 10) == [90.0] + [0.0] * 9


def test_it_is_tried_again_after_a_cooldown_that_doubles(tmp_path, clock):
    router = _router(tmp_path, clock, lambda m, i: m == BIG)
    cooldowns = []
    for _ in range(6):
        assert _waits(router, clock, 2) == [90.0, 0.0]
        cooldowns.append(router.index.breaker_get(BIG)["cooldown_s"])
        clock.sleep(cooldowns[-1])
    assert cooldowns == [30.0, 60.0, 120.0, 240.0, 300.0, 300.0]


def test_a_shorter_time_limit_counts_as_a_hang_too(tmp_path, clock):
    router = _router(tmp_path, clock, lambda m, i: m == BIG, request_timeout_s=15.0)
    assert _waits(router, clock, 5) == [15.0] + [0.0] * 4


def test_a_quick_failure_still_takes_three_in_a_row(tmp_path, clock):
    router = _router(tmp_path, clock, lambda m, i: False)
    router._transport = lambda *a: (503, {"error": "overloaded"})
    states = []
    for _ in range(3):
        router.dial(BIG, {"messages": []}, "chat", "request")
        states.append(router.index.breaker_get(BIG)["state"])
    assert states == ["healthy", "healthy", "down"]


def test_limit_three_hanging_models_use_up_one_request(tmp_path, clock):
    """What stays of the issue, and what the README says about it: inside one
    request each model that hangs costs 90 of the 280 seconds. After three of
    them the request ends, and the model that would answer is not asked."""
    hanging = [f"vendor/hangs-{n}-120b" for n in range(3)]
    models = [*hanging, SMALL]
    router = _router(tmp_path, clock, lambda m, i: m in hanging, models=models)
    start = clock.now
    result = router.route(models, {"messages": []}, "chat",
                          [{"role": "user", "content": "ready?"}])
    assert not result.ok
    assert clock.now - start == 270.0
    assert [a.model_id for a in result.attempts if a.status == "http-598"] == hanging
    # The next caller is answered. The first two cooldowns are over by then, so
    # both models get one more try.
    assert _waits(router, clock, 1, models) == [180.0]
