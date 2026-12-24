"""What a client sees: status codes, error bodies and headers. A function stands in for the
provider.
"""

from __future__ import annotations

import pytest

from model_mesh.app import app
from model_mesh.index import Index
from model_mesh.router import Router, RouterConfig

OK_BODY = {
    "choices": [{"message": {"content": '{"facts": ["x"]}'}}],
    "model": "m1",
}

EMPTY_BODY = {
    "choices": [{"message": {"content": None, "reasoning_content": "Hmm."}}],
    "model": "bad1",
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """The app with an index and a router of its own."""
    import model_mesh.app as A

    idx = Index(tmp_path / "http.db")
    idx.sync_catalog("nim", {"m1"})
    idx.ensure_model("m1")

    def transport(url, body, headers, timeout):
        if body.get("model") == "m1":
            return 200, OK_BODY
        if body.get("model") == "bad1":
            return 200, EMPTY_BODY
        return 404, {"error": "not found"}

    router = Router(idx, "http://up/v1", "k", RouterConfig(), transport=transport)
    monkeypatch.setattr(A, "INDEX", idx)
    monkeypatch.setattr(A, "ROUTER", router)
    # /health asks for the provider's list.
    monkeypatch.setattr(A, "fetch_catalog", lambda *a, **k: {"data": []})
    from fastapi.testclient import TestClient

    with TestClient(app) as c:
        yield c, idx


def test_chat_success_carries_mesh_headers(client):
    c, _ = client
    r = c.post("/v1/chat/completions", json={
        "model": "auto/retain",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert r.status_code == 200
    assert r.headers["x-mesh-routed-model"] == "m1"
    assert int(r.headers["x-mesh-attempts"]) >= 1


def test_unknown_alias_is_honest_503_with_evidence(client):
    """The name leaves no trace."""
    c, idx = client
    r = c.post("/v1/chat/completions", json={
        "model": "auto/nonexistent", "messages": [],
    })
    assert r.status_code == 502 or r.status_code == 503
    assert idx.breaker_all() == {}
    with idx._lock:
        n = idx._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    assert n == 0


def test_health_deep_503_when_alias_cannot_serve(client):
    """No model is allowed, and none has answered lately."""
    c, idx = client
    # Enough failures for the success rule.
    for _ in range(4):
        idx.record("m1", "retain", "request", "http-500", 1000.0)
    r = c.get("/health")
    assert r.status_code == 503
    assert any("cannot serve" in p for p in r.json()["problems"].values())


def test_health_idle_alias_is_degraded_not_503(client):
    """Without requests there is no fresh evidence. That is no failure."""
    import time as _t

    c, idx = client
    # The failures are hours old.
    with idx._lock:
        for i in range(4):
            idx._conn.execute(
                "INSERT INTO samples (model_id, ts, op_class, source,"
                " latency_ms, status, payload_chars) VALUES (?,?,?,?,?,?,?)",
                ("m1", _t.time() - 20000 + i, "retain", "request",
                 1000.0, "http-500", 10),
            )
        idx._conn.commit()
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert any("idle" in v for v in body["degraded"].values())


def test_health_degraded_when_sweep_backstop_serving(client):
    """No model is allowed, but one has just answered in the last round of a request."""
    c, idx = client
    # 1 of 20 is too little for the success rule.
    idx.record("m1", "retain", "request", "ok", 900.0)
    for _ in range(19):
        idx.record("m1", "retain", "request", "http-429", 500.0)
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert any("sweep backstop" in v for v in body["degraded"].values())


def test_health_ok_with_a_serving_model(client):
    c, idx = client
    for _ in range(4):
        idx.record("m1", "retain", "request", "ok", 900.0)
    assert c.get("/health").status_code == 200


def test_mesh_status_exposes_rank_inputs(client):
    """The page shows the order and what it is made from."""
    c, _ = client
    body = c.get("/mesh/status").json()
    retain = body["aliases"]["auto/retain"]
    assert "ranking_all" in retain and "rank_inputs" in retain
    assert "scores" in retain and "timeouts" in retain
    assert set(retain["ranking_all"]) == set(retain["rank_inputs"])


def test_v1_models_lists_aliases_and_upstream(client):
    c, _ = client
    body = c.get("/v1/models").json()
    ids = [m["id"] for m in body["data"]]
    for alias in ("auto/retain", "auto/consolidation", "auto/reflect", "auto/evolve"):
        assert alias in ids


def test_raw_path_rejects_fidelity_fail_body(client):
    """`dial` returns the body of a wrong answer too, so the app has to look at the status."""
    c, _ = client
    r = c.post("/v1/chat/completions", json={
        "model": "bad1", "messages": [{"role": "user", "content": "hi"}],
    })
    assert r.status_code == 502
    assert "attempt" in r.json()
