"""The rules about evidence also hold for a model whose rest is over.

Otherwise a rest would help a failing model: it would come back before the models that
the rules leave out.
"""

from __future__ import annotations

import time

from model_mesh.index import Index, OK
from model_mesh.router import Router, RouterConfig


def _seed(tmp_path):
    idx = Index(tmp_path / f"floor-{time.time_ns()}.db")
    for m in ("bad/big-120b", "good/small-8b"):
        idx.ensure_model(m)
    return idx


def _router(idx) -> Router:
    return Router(idx, "http://unused.invalid/v1", lambda: "k",
                  RouterConfig(min_samples_for_floor=4, min_success_rate=0.5))


def _measure(idx, mid, *, oks: int, fails: int, latency_ms: float = 500.0):
    for _ in range(fails):
        idx.record(mid, "retain", "request", "http-429", latency_ms)
    for _ in range(oks):
        idx.record(mid, "retain", "request", OK, latency_ms)


def test_expired_cooldown_does_not_bypass_the_success_floor(tmp_path):
    idx = _seed(tmp_path)
    _measure(idx, "bad/big-120b", oks=1, fails=139)
    idx.breaker_set("bad/big-120b", state="down", consec_fails=145,
                    cooldown_s=120.0, cooldown_until=time.time() - 1.0)
    r = _router(idx)
    assert not r.eligible("bad/big-120b", "retain")


def test_failing_leader_does_not_outrank_a_working_model(tmp_path):
    idx = _seed(tmp_path)
    _measure(idx, "bad/big-120b", oks=1, fails=139)
    idx.breaker_set("bad/big-120b", state="down", consec_fails=145,
                    cooldown_s=120.0, cooldown_until=time.time() - 1.0)
    _measure(idx, "good/small-8b", oks=9, fails=1)
    r = _router(idx)
    order = r.ranked(["bad/big-120b", "good/small-8b"], "retain")
    assert order and order[0] == "good/small-8b"


def test_auth_expired_cooldown_also_respects_the_floors(tmp_path):
    idx = _seed(tmp_path)
    _measure(idx, "bad/big-120b", oks=1, fails=139)
    idx.breaker_set("bad/big-120b", state="auth", consec_fails=3,
                    cooldown_s=120.0, cooldown_until=time.time() - 1.0)
    r = _router(idx)
    assert not r.eligible("bad/big-120b", "retain")


def test_unmeasured_model_still_returns_after_cooldown(tmp_path):
    """Without evidence against it, a model comes back. Otherwise none ever would."""
    idx = _seed(tmp_path)
    idx.breaker_set("good/small-8b", state="down", consec_fails=3,
                    cooldown_s=120.0, cooldown_until=time.time() - 1.0)
    r = _router(idx)
    assert r.eligible("good/small-8b", "retain")


def test_eligible_stays_read_only(tmp_path):
    """See test_readonly_introspection.py."""
    idx = _seed(tmp_path)
    _measure(idx, "bad/big-120b", oks=1, fails=139)
    idx.breaker_set("bad/big-120b", state="down", consec_fails=145,
                    cooldown_s=120.0, cooldown_until=time.time() - 1.0)
    r = _router(idx)
    r.eligible("bad/big-120b", "retain")
    r.ranked(["bad/big-120b"], "retain")
    assert idx.breaker_get("bad/big-120b")["state"] == "down"
