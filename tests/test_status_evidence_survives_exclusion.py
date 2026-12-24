"""/mesh/status shows the evidence for every model, also when the rules leave them all out.

Otherwise "tried and failed" would look like "never tried".
"""

from __future__ import annotations

import pytest

from model_mesh.app import app
from model_mesh.index import Index, OK
from model_mesh.router import Router, RouterConfig


def _client(tmp_path, monkeypatch, *, status: str, n: int):
    import model_mesh.app as A

    idx = Index(tmp_path / "status-evidence.db")
    models = {"bad/big-120b", "bad/other-70b"}
    idx.sync_catalog("nim", models)
    for m in models:
        idx.ensure_model(m)
        for _ in range(n):
            idx.record(m, "retain", "request", status, 500.0)

    router = Router(idx, "http://up/v1", "k", RouterConfig(
        min_samples_for_floor=4, min_success_rate=0.5,
    ), transport=lambda *a: (429, {"error": "busy"}))

    monkeypatch.setattr(A, "INDEX", idx)
    monkeypatch.setattr(A, "ROUTER", router)
    monkeypatch.setattr(A, "fetch_catalog", lambda *a, **k: {"data": []})
    monkeypatch.setattr(
        A, "CFG",
        {"provider": {"name": "nim"},
         "aliases": {"auto/retain": {"op_class": "retain",
                                     "include": [], "exclude": []}}},
    )
    from fastapi.testclient import TestClient

    return TestClient(app)


@pytest.fixture()
def excluded_pool(tmp_path, monkeypatch):
    """Every model has only failures, so none is in the order."""
    with _client(tmp_path, monkeypatch, status="http-429", n=10) as c:
        yield c.get("/mesh/status").json()["aliases"]["auto/retain"]


def test_scores_survive_a_whole_pool_exclusion(excluded_pool):
    body = excluded_pool
    assert body["ranking_all"] == []
    assert body["scores"]
    for mid, s in body["scores"].items():
        assert s["n"] == 10
        assert s["success_rate"] == 0.0


def test_rank_inputs_survive_a_whole_pool_exclusion(excluded_pool):
    assert excluded_pool["rank_inputs"]
    assert {v["bucket"] for v in excluded_pool["rank_inputs"].values()} == {
        "failing"
    }


def test_admitted_models_still_reported(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, status=OK, n=6) as c:
        body = c.get("/mesh/status").json()["aliases"]["auto/retain"]
    assert body["ranking_all"]
    for s in body["scores"].values():
        assert s["success_rate"] == 1.0
