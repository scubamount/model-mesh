"""A 429 is about the key, so after one no model is asked for a while."""

import time
from types import SimpleNamespace

import pytest

from model_mesh.index import Index
from model_mesh.router import Router, RouterConfig


BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}


def _mk(tmp_path, transport, **cfg_over):
    index = Index(tmp_path / "mesh.db")
    for m in ("m-a", "m-b"):
        index.ensure_model(m)
    # One limit for all lanes: the one that the test names.
    cfg_over.setdefault("request_timeout_s_by_op_class", {})
    cfg = RouterConfig(**cfg_over)
    r = Router(index, "http://up", "k", cfg=cfg, transport=transport)
    return index, r


def test_429_arms_provider_pause(tmp_path):
    calls = []

    def transport(url, body, headers, timeout):
        calls.append(body["model"])
        return 429, {"error": "throttled", "_retry_after_s": 30.0}

    _, r = _mk(tmp_path, transport, request_timeout_s=10.0)
    r.dial("m-a", BODY, "retain", "request")
    assert r._provider_pause_until > time.time() + 25.0
    # The pause is longer than the time for this try, so there is no second request.
    _, att = r.dial("m-b", BODY, "retain", "request")
    assert att.status == "skipped-provider-pause"
    assert calls == ["m-a"]


def test_429_without_retry_after_uses_default(tmp_path):
    def transport(url, body, headers, timeout):
        return 429, {"error": "throttled"}

    _, r = _mk(tmp_path, transport, provider_pause_default_s=5.0)
    t0 = time.time()
    r.dial("m-a", BODY, "retain", "request")
    assert 3.0 < r._provider_pause_until - t0 <= 5.5


def test_retry_after_capped(tmp_path):
    def transport(url, body, headers, timeout):
        return 429, {"error": "throttled", "_retry_after_s": 86400.0}

    _, r = _mk(tmp_path, transport, provider_pause_max_s=60.0)
    t0 = time.time()
    r.dial("m-a", BODY, "retain", "request")
    assert r._provider_pause_until - t0 <= 61.0


def test_pause_never_shortened(tmp_path):
    """Another request gets a longer pause while this one is under way."""
    holder = {}

    def transport(url, body, headers, timeout):
        holder["big"] = time.time() + 55.0
        holder["router"]._provider_pause_until = holder["big"]
        return 429, {"error": "throttled", "_retry_after_s": 1.0}

    _, r = _mk(tmp_path, transport)
    holder["router"] = r
    r.dial("m-a", BODY, "retain", "request")
    assert r._provider_pause_until == holder["big"]


def test_short_pause_waits_then_dials(tmp_path):
    calls = []

    def transport(url, body, headers, timeout):
        calls.append(body["model"])
        return 200, {"choices": [{"message": {"content": '{"facts":["x"]}'}}]}

    _, r = _mk(tmp_path, transport)
    r._provider_pause_until = time.time() + 0.2
    t0 = time.monotonic()
    payload, att = r.dial("m-a", BODY, "retain", "request", timeout=30.0)
    assert att.status == "ok"
    assert time.monotonic() - t0 >= 0.15
    assert calls == ["m-a"]


def test_a_longer_pause_that_starts_during_the_wait_is_waited_out_too(tmp_path, monkeypatch):
    """Several requests wait at the same time, and another one can get a 429."""
    _, r = _mk(tmp_path, lambda *a: (200, {"choices": [{"message": {
        "content": '{"facts":["x"]}'}}]}))
    now = [1000.0]

    def sleep(seconds):
        now[0] += seconds
        r._provider_pause_until = 1008.0

    monkeypatch.setattr("model_mesh.router.time", SimpleNamespace(
        time=lambda: now[0], monotonic=lambda: now[0], sleep=sleep))
    r._provider_pause_until = 1003.0
    _, att = r.dial("m-a", BODY, "retain", "request", timeout=30.0)
    assert att.status == "ok" and now[0] == 1008.0


def test_skipped_pause_records_no_sample(tmp_path):
    """That a model was not asked says nothing about it."""
    def transport(url, body, headers, timeout):
        return 429, {"error": "throttled", "_retry_after_s": 30.0}

    index, r = _mk(tmp_path, transport, request_timeout_s=10.0)
    r.dial("m-a", BODY, "retain", "request")          # the pause starts
    r.dial("m-b", BODY, "retain", "request")          # not asked
    assert index.score("m-b", "retain") is None
