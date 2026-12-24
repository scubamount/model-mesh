"""Looking at the status changes nothing. A rest that is over ends with the next try."""

from __future__ import annotations

import time

import pytest

from model_mesh.index import Index
from model_mesh.router import Router, RouterConfig


def _seeded_router(tmp_path, state: str) -> tuple[Router, str]:
    idx = Index(tmp_path / "mesh.db")
    idx.sync_catalog("nim", {"m1"})
    idx.breaker_set(
        "m1", state=state, consec_fails=3,
        cooldown_s=120.0, cooldown_until=time.time() - 1.0,  # expired
    )
    r = Router(idx, "http://up/v1", "k", RouterConfig(),
               transport=lambda *a: (200, {"choices": [{"message": {"content": '{"facts":["x"]}'}}]}))
    return r, "m1"


@pytest.mark.parametrize("state", ["down", "auth"])
def test_ranked_does_not_transition_breaker(tmp_path, state):
    r, m = _seeded_router(tmp_path, state)
    assert r.index.breaker_get(m)["state"] == state
    # /mesh/status asks this.
    order = r.ranked([m], "retain")
    assert m in order
    assert r.index.breaker_get(m)["state"] == state


@pytest.mark.parametrize("state", ["down", "auth"])
def test_health_does_not_transition_breaker(tmp_path, state):
    r, m = _seeded_router(tmp_path, state)
    assert r.index.breaker_get(m)["state"] == state
    from model_mesh.config import DEFAULTS
    CFG = dict(DEFAULTS)
    CFG["aliases"] = {"auto/retain": {"op_class": "retain", "include": [], "exclude": []}}
    # /health asks this.
    healthy = [x for x in [m] if r.eligible(x, "retain")]
    assert healthy
    assert r.index.breaker_get(m)["state"] == state


@pytest.mark.parametrize("state", ["down", "auth"])
def test_dial_still_transitions_on_real_attempt(tmp_path, state):
    r, m = _seeded_router(tmp_path, state)
    payload, _ = r.dial(m, {"messages": []}, "retain", source="request")
    assert payload is not None
    assert r.index.breaker_get(m)["state"] in ("recovering", "healthy")


@pytest.mark.parametrize("state", ["down", "auth"])
def test_route_still_recovers_through_cascade(tmp_path, state):
    r, m = _seeded_router(tmp_path, state)
    res = r.route([m], {"messages": []}, "retain")
    assert res.ok
    assert r.index.breaker_get(m)["state"] in ("recovering", "healthy")
