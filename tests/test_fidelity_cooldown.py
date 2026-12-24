"""The rest after answers in the wrong form.

A wrong form can be bad luck, so this rest is short. It holds for one model in one lane,
and it is kept in memory only.
"""

import threading
import time

import pytest

from model_mesh.router import Router, RouterConfig


class FakeIndex:
    """Only what `eligible` asks for. Any other question ends with an AttributeError."""

    def __init__(self, reject=None):
        self._reject = reject
        self.breaker_get_calls = []

    def unrebutted_reject(self, model_id, op_class):
        return self._reject

    def score(self, model_id, op_class):
        return None

    def breaker_get(self, model_id):
        self.breaker_get_calls.append(model_id)
        return {"state": "healthy", "cooldown_until": 0.0}

    def breaker_set(self, *a, **k):
        pass

    def last_sample_ts(self, model_id, op_class):
        return time.time()

    def last_success_ts(self, model_id, op_class):
        # Never, so only the router itself ends a rest here.
        return None


@pytest.fixture
def cfg():
    return RouterConfig(fidelity_cooldown_base_s=60.0, fidelity_cooldown_max_s=900.0)


@pytest.fixture
def router(cfg):
    r = Router.__new__(Router)
    r.cfg = cfg
    r.index = FakeIndex()
    # What __init__ would set.
    r._quota = {}
    r._quota_lock = threading.Lock()
    r._provider_pause_until = 0.0
    r._init_cooldown_state()
    return r


MODEL = "nvidia/nemotron-3-super-120b-a12b"


def test_two_consecutive_fidelity_fails_arm_a_cooldown_not_a_seven_day_bench(router):
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")
    assert router.eligible(MODEL, "reflect") is False


def test_one_fidelity_fail_does_not_bench(router):
    router._fidelity_fail(MODEL, "reflect")
    assert router.eligible(MODEL, "reflect") is True


def test_cooldown_is_minutes_scale_not_days(router):
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")
    remaining = router._fidelity_cooldown_left(MODEL, "reflect")
    assert 0 < remaining <= router.cfg.fidelity_cooldown_base_s
    assert remaining < 3600


def test_cooldown_expires_and_the_model_returns(router):
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")
    assert router.eligible(MODEL, "reflect") is False

    router._advance_clock(router.cfg.fidelity_cooldown_base_s + 1.0)
    assert router.eligible(MODEL, "reflect") is True


def test_a_success_clears_the_cooldown_immediately(router):
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")
    assert router.eligible(MODEL, "reflect") is False

    router._fidelity_succeed(MODEL, "reflect")
    assert router.eligible(MODEL, "reflect") is True


def test_repeat_fails_inside_the_window_do_not_extend_it(router):
    """Several requests can fail at the same time."""
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")
    first = router._fidelity_cooldown_left(MODEL, "reflect")

    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")
    assert router._fidelity_cooldown_left(MODEL, "reflect") <= first


def test_cooldown_is_scoped_per_op_class(router):
    """A model can be good at one form and bad at another."""
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")
    assert router.eligible(MODEL, "reflect") is False
    assert router.eligible(MODEL, "retain") is True


def test_cooldown_is_scoped_per_model(router):
    other = "nvidia/nemotron-3-ultra-550b-a55b"
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")
    assert router.eligible(other, "reflect") is True


def test_deterministic_reject_gate_is_untouched(router):
    """A refusal with 400, 413 or 422 has a rule of its own. test_pool.py tests it with a real
    index."""
    router.index._reject = {"since": time.time(), "status": "http-400"}
    router._fidelity_fail(MODEL, "reflect")
    assert router.eligible(MODEL, "reflect") is False


def test_restart_drops_the_cooldown_and_the_model_is_tried_again(router):
    """In memory only, so that an old state can not keep a model out."""
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")

    fresh = Router.__new__(Router)
    fresh.cfg = router.cfg
    fresh.index = router.index
    fresh._quota = {}
    fresh._quota_lock = threading.Lock()
    fresh._provider_pause_until = 0.0
    fresh._init_cooldown_state()
    assert fresh.eligible(MODEL, "reflect") is True


def test_cooldown_state_is_lock_guarded(router):
    """/mesh/status and /health ask while requests are under way."""
    router._fidelity_fail(MODEL, "reflect")
    router._fidelity_fail(MODEL, "reflect")

    errors = []

    def hammer():
        try:
            for _ in range(300):
                router.eligible(MODEL, "reflect")
        except Exception as exc:            # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=hammer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert hasattr(router, "_fidelity_lock")


def test_no_stored_fidelity_fails_setting_remains():
    """These two numbers are all the settings of this rest."""
    from model_mesh.config import DEFAULTS

    r = DEFAULTS["router"]
    assert "fidelity_fails_for_floor" not in r
    assert isinstance(r["fidelity_cooldown_base_s"], float)
    assert isinstance(r["fidelity_cooldown_max_s"], float)
