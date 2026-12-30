"""Why a model is left out. One function decides it, and /mesh/status and the audit file
show what that function says.
"""

import time

import pytest

from model_mesh.index import OK, Index
from model_mesh.router import Router, RouterConfig

HANG = (599, {"error": "timeout"})
GOOD = (200, {"choices": [{"message": {"content": '{"facts": ["x"]}'}}]})


@pytest.fixture()
def index(tmp_path):
    return Index(tmp_path / "mesh.db")


def _router(index, **cfg):
    return Router(index, "http://up/v1", "k", RouterConfig(**cfg),
                  transport=lambda u, b, h, t: GOOD)


def _samples(index, model, op, statuses_ms):
    index.ensure_model(model)
    for status, ms in statuses_ms:
        index.record(model, op, "request", status, ms)


# --- one function decides

def test_eligible_is_exactly_exclusion_reason_is_none(index):
    r = _router(index)
    _samples(index, "fine", "retain", [(OK, 1000.0)] * 5)
    _samples(index, "failing", "retain", [("http-503", 1000.0)] * 5)
    _samples(index, "slow", "retain", [(OK, 200_000.0)] * 5)
    index.ensure_model("unknown")
    for m in ("fine", "failing", "slow", "unknown"):
        assert r.eligible(m, "retain") == (r.exclusion_reason(m, "retain") is None), m


def test_every_declared_reason_is_one_the_predicate_can_return():
    """Read from the source. Whether a rule can take effect is another question: see
    test_budget_floor_cannot_fire_at_default_config."""
    import inspect
    src = inspect.getsource(Router.exclusion_reason)
    for reason in Router.EXCLUSION_REASONS:
        assert f'return "{reason}"' in src
    returned = set()
    for line in src.splitlines():
        line = line.strip()
        if line.startswith('return "'):
            returned.add(line.split('"')[1])
    assert returned == set(Router.EXCLUSION_REASONS), returned ^ set(Router.EXCLUSION_REASONS)


# --- each rule gives its own name

def test_success_floor_reports_success_floor(index):
    r = _router(index)
    _samples(index, "m", "retain", [("http-503", 1000.0)] * 5)
    assert r.exclusion_reason("m", "retain") == "success_floor"


def test_latency_floor_reports_latency_floor(index):
    """It answers every time, but more slowly than the lane allows."""
    r = _router(index)
    ceiling = r.cfg.latency_ceiling_ms("retain")
    _samples(index, "m", "retain", [(OK, ceiling + 5_000.0)] * 5)
    assert r.exclusion_reason("m", "retain") == "latency_floor"


def test_reject_reports_reject(index):
    r = _router(index)
    _samples(index, "m", "retain", [("http-400", 50.0)])
    assert r.exclusion_reason("m", "retain") == "reject"


def test_fidelity_cooldown_reports_fidelity_cooldown(index):
    r = _router(index)
    index.ensure_model("m")
    r._fidelity_fail("m", "retain")
    r._fidelity_fail("m", "retain")
    assert r.exclusion_reason("m", "retain") == "fidelity_cooldown"


def test_breaker_cooldown_reports_breaker_cooldown(index):
    r = _router(index)
    index.ensure_model("m")
    index.breaker_set("m", state="down", consec_fails=3,
                      cooldown_until=time.time() + 60.0, cooldown_s=60.0)
    assert r.exclusion_reason("m", "retain") == "breaker_cooldown"


def test_first_gate_wins_so_a_model_is_counted_once(index):
    """Otherwise the counts would add up to more models than there are."""
    r = _router(index)
    _samples(index, "m", "retain",
             [("http-503", 1000.0)] * 4 + [("http-400", 50.0)])
    assert r.exclusion_reason("m", "retain") == "reject"


def test_an_unknown_model_is_eligible(index):
    r = _router(index)
    index.ensure_model("m")
    assert r.exclusion_reason("m", "retain") is None


# --- the router passes the reasons on

def test_ranked_with_reasons_partitions_the_pool(index):
    """A model is in the order or has a reason, never both and never neither."""
    r = _router(index)
    _samples(index, "good", "retain", [(OK, 1000.0)] * 5)
    _samples(index, "bad", "retain", [("http-503", 1000.0)] * 5)
    index.ensure_model("new")
    pool = ["good", "bad", "new"]
    ranked, excluded = r.ranked_with_reasons(pool, "retain")
    assert set(ranked) | set(excluded) == set(pool)
    assert not set(ranked) & set(excluded)
    assert excluded == {"bad": "success_floor"}
    assert ranked == r.ranked(pool, "retain")


def test_route_reports_what_ranking_excluded(index):
    r = _router(index)
    _samples(index, "good", "retain", [(OK, 1000.0)] * 5)
    _samples(index, "bad", "retain", [("http-503", 1000.0)] * 5)
    res = r.route(["good", "bad"], {"messages": []}, "retain")
    assert res.ok
    assert res.excluded == {"bad": "success_floor"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    import model_mesh.app as A
    idx = Index(tmp_path / "http.db")
    idx.sync_catalog("nim", {"m-good", "m-bad"})
    _samples(idx, "m-good", "retain", [(OK, 1000.0)] * 5)
    _samples(idx, "m-bad", "retain", [("http-503", 1000.0)] * 5)
    router = Router(idx, "http://up/v1", "k", RouterConfig(),
                    transport=lambda u, b, h, t: GOOD)
    monkeypatch.setattr(A, "INDEX", idx)
    monkeypatch.setattr(A, "ROUTER", router)
    monkeypatch.setattr(A, "_state_dir", lambda: tmp_path)
    monkeypatch.setattr(A, "fetch_catalog", lambda *a, **k: {"data": []})
    from fastapi.testclient import TestClient
    with TestClient(A.app) as c:
        yield c, tmp_path


def test_each_routed_request_appends_one_exclusion_record(client):
    import json
    c, home = client
    for _ in range(2):
        r = c.post("/v1/chat/completions", json={
            "model": "auto/retain", "messages": [{"role": "user", "content": "x"}]})
        assert r.status_code == 200, r.text
    lines = (home / "audit" / "exclusions.jsonl").read_text().splitlines()
    assert len(lines) == 2, lines
    rec = json.loads(lines[-1])
    assert rec["alias"] == "auto/retain"
    assert rec["excluded_by"] == {"success_floor": 1}
    assert rec["ok"] is True
    assert rec["pool"] - rec["ranked"] == 1
    import sqlite3
    with sqlite3.connect(home / "http.db") as db:
        for record in map(json.loads, lines):
            samples = db.execute(
                "SELECT status FROM samples WHERE request_id=?",
                (record["request_id"],),
            ).fetchall()
            assert samples == [("ok",)]
            assert record["dial_count"] == 1
            assert record["skip_counts"] == {}
            assert record["terminal_category"] == "success"
            assert record["elapsed_ms"] >= 0
        assert len({json.loads(line)["request_id"] for line in lines}) == 2


def test_mesh_status_publishes_reasons(client):
    c, _ = client
    a = c.get("/mesh/status").json()["aliases"]["auto/retain"]
    assert a["excluded"] == {"m-bad": "success_floor"}
    assert a["excluded_by"] == {"success_floor": 1}


def test_mesh_exclusions_splits_by_request_outcome(client):
    """What a rule costs shows in the requests that failed."""
    import json
    c, home = client
    path = home / "audit" / "exclusions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    rows = [
        {"ts": now, "alias": "auto/x", "excluded_by": {"latency_floor": 2}, "ok": False},
        {"ts": now, "alias": "auto/x", "excluded_by": {"latency_floor": 1,
                                                       "success_floor": 3}, "ok": True},
        {"ts": now - 10 * 86400, "alias": "auto/x",
         "excluded_by": {"latency_floor": 9}, "ok": False},   # outside window
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = c.get("/mesh/exclusions", params={"hours": 24}).json()["aliases"]["auto/x"]
    assert s["requests"] == 2 and s["failed"] == 1
    assert s["excluded_by"] == {"latency_floor": 3, "success_floor": 3}
    # Two models were left out, in one request.
    assert s["failed_excluded_by"] == {"latency_floor": 2}
    assert s["failed_requests_with"] == {"latency_floor": 1}


def test_mesh_exclusions_survives_malformed_lines(client):
    """One broken line must not hide the others."""
    import json
    c, home = client
    path = home / "audit" / "exclusions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    good = {"ts": time.time(), "alias": "auto/x",
            "excluded_by": {"success_floor": 1}, "ok": True}
    path.write_text("not json\n[1, 2]\n{\"no_alias\": 1}\n"
                    + json.dumps(good) + "\n")
    r = c.get("/mesh/exclusions", params={"hours": 24})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["aliases"]["auto/x"]["requests"] == 1
    assert body["skipped_lines"] == 3


def test_audit_file_rolls_over_instead_of_growing_forever(client, monkeypatch):
    import model_mesh.app as A
    c, home = client
    monkeypatch.setattr(A, "_EXCLUSIONS_MAX_BYTES", 200)
    for _ in range(4):
        c.post("/v1/chat/completions", json={
            "model": "auto/retain", "messages": [{"role": "user", "content": "x"}]})
    path = home / "audit" / "exclusions.jsonl"
    assert path.with_suffix(".jsonl.1").is_file()
    assert path.stat().st_size <= 200 + 400


def test_an_audit_write_failure_never_fails_the_request(client, monkeypatch):
    import model_mesh.app as A
    c, _ = client

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(A, "_audit", boom)
    r = c.post("/v1/chat/completions", json={
        "model": "auto/retain", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200, r.text


def test_budget_floor_cannot_fire_at_default_config():
    """A model gets to this rule only when its answers are quicker than the time limit. Then an
    average try and a second full one take at most two limits, and those fit into the time of
    a request. With other settings it takes effect: see test_router_expected_dial_cost.py."""
    from model_mesh.config import DEFAULTS
    c = RouterConfig(**DEFAULTS["router"])
    lanes = ["retain", "consolidation", "reflect", "evolve", None]
    assert all(2 * c.request_timeout_for(oc) <= c.total_budget_s for oc in lanes), (
        {oc: c.request_timeout_for(oc) for oc in lanes}, c.total_budget_s)


def test_mesh_exclusions_parses_off_the_event_loop(client, monkeypatch):
    """The file can be large, and reading it must not keep the other requests waiting. The test
    client runs the event loop in a thread of its own, so its number is taken from inside."""
    import threading
    import model_mesh.app as A
    c, _ = client
    seen = {}
    real_summarise = A._summarise_exclusions
    real_handler_to_thread = A.asyncio.to_thread

    def spy(hours):
        seen["work"] = threading.get_ident()
        return real_summarise(hours)

    async def to_thread_spy(fn, *args, **kwargs):
        seen["loop"] = threading.get_ident()      # this runs on the loop
        return await real_handler_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(A, "_summarise_exclusions", spy)
    monkeypatch.setattr(A.asyncio, "to_thread", to_thread_spy)
    assert c.get("/mesh/exclusions").status_code == 200
    assert "work" in seen
    assert "loop" in seen
    assert seen["work"] != seen["loop"]
