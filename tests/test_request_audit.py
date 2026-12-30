"""Request accounting includes recovery probes, but never counts skips as I/O."""

import sqlite3

from model_mesh.index import Index
from model_mesh.router import Router, RouterConfig
import pytest

GOOD = {"choices": [{"message": {"content": '{"facts": ["x"]}'}}]}


def test_recovery_probe_and_retry_join_the_client_request(tmp_path):
    path = tmp_path / "mesh.db"
    index = Index(path)
    index.ensure_model("m")
    replies = iter([(503, {}), (200, GOOD), (200, GOOD)])
    router = Router(
        index,
        "http://test",
        "test",
        RouterConfig(),
        transport=lambda *args: next(replies),
    )
    result = router.route(
        ["m"], {"messages": []}, "retain", [{"role": "user", "content": "probe"}]
    )
    assert result.ok
    audit = result.audit_fields()
    assert audit["dial_count"] == 3
    assert audit["probe_dial_count"] == 1
    with sqlite3.connect(path) as db:
        rows = db.execute(
            "SELECT source, request_id FROM samples ORDER BY id"
        ).fetchall()
    assert rows == [
        ("request", result.request_id),
        ("probe", result.request_id),
        ("request", result.request_id),
    ]


def test_failed_recovery_probe_counts_once(tmp_path):
    index = Index(tmp_path / "mesh.db")
    index.ensure_model("m")
    replies = iter([(503, {}), (401, {})])
    router = Router(
        index,
        "http://test",
        "test",
        RouterConfig(),
        transport=lambda *args: next(replies),
    )
    result = router.route(
        ["m"], {"messages": []}, "retain", [{"role": "user", "content": "probe"}]
    )
    audit = result.audit_fields()
    assert audit["dial_count"] == 2
    assert audit["probe_dial_count"] == 1
    assert audit["status_counts"] == {"http-503": 1, "http-401": 1}


def test_budget_skip_has_id_but_no_model_sample(tmp_path):
    path = tmp_path / "mesh.db"
    index = Index(path)
    index.ensure_model("m")

    def forbidden(*args):
        raise AssertionError("budget-starved request must not dial")

    router = Router(
        index,
        "http://test",
        "test",
        RouterConfig(total_budget_s=0),
        transport=forbidden,
    )
    result = router.route(["m"], {"messages": []}, "retain")
    audit = result.audit_fields()
    assert result.request_id
    assert audit["dial_count"] == 0
    assert audit["skip_counts"] == {"skipped-budget": 1}
    assert audit["terminal_category"] == "budget_exhausted"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM samples").fetchone() == (0,)


@pytest.mark.parametrize("mode", ["quota", "failure", "empty", "sweep"])
def test_terminal_accounting(tmp_path, mode):
    index = Index(tmp_path / "mesh.db")
    index.ensure_model("m")
    calls = []

    def transport(*args):
        calls.append(args)
        return (200, GOOD) if mode == "sweep" else (503, {})

    router = Router(
        index,
        "http://test",
        "test",
        RouterConfig(max_attempts=0 if mode == "sweep" else 8),
        transport=transport,
    )
    if mode == "quota":
        router._on_quota_hit("m", 60)
    result = router.route([] if mode == "empty" else ["m"], {"messages": []}, "retain")
    audit = result.audit_fields()
    assert audit["dial_count"] == len(calls)
    assert (
        audit["terminal_category"]
        == {
            "quota": "locally_skipped",
            "failure": "upstream_attempts_failed",
            "empty": "no_attempts",
            "sweep": "success",
        }[mode]
    )
    assert result.request_id and result.elapsed_ms >= 0


def test_audit_elapsed_is_monotonic_wall_time(tmp_path, monkeypatch):
    """A frozen clock would make every failed cascade look instantaneous, which
    is exactly the 'how long did we stall' question the field exists to answer."""
    import time as real_time

    index = Index(tmp_path / "mesh.db")
    index.ensure_model("m")
    clock = [100.0]
    monkeypatch.setattr(real_time, "monotonic", lambda: clock[0])

    def transport(*args):
        clock[0] += 2.5
        return 503, {}

    router = Router(index, "http://test", "test", RouterConfig(), transport=transport)
    result = router.route(["m"], {"messages": []}, "retain")
    assert result.elapsed_ms == 2500.0
