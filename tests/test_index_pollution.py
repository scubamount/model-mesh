"""What leaves no trace in the index: names that no provider lists, and faults of this
computer.
"""

from __future__ import annotations

import socket
import urllib.error

import pytest

from model_mesh.index import Index
from model_mesh.router import Router, RouterConfig, _is_local_resolver_failure


@pytest.fixture()
def idx(tmp_path):
    return Index(tmp_path / "pollution.db")


def test_mark_gone_refuses_unknown_id(idx):
    idx.mark_gone("client-invented/model", "http-404")
    assert idx.breaker_all() == {}
    assert idx.live_models() == []


def test_record_refuses_unknown_id(idx):
    idx.record("client-invented/model", "retain", "request", "ok", 100.0)
    with idx._lock:
        n = idx._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    assert n == 0


def test_known_but_eol_model_still_records(idx):
    """A gone model gets another test after a week, and that one needs a record."""
    idx.sync_catalog("nim", {"real/model"})
    idx.mark_gone("real/model", "http-404")
    idx.record("real/model", "retain", "probe", "ok", 100.0)
    s = idx.score("real/model", "retain")
    assert s is not None and s.n == 1


def test_empty_string_is_not_a_model(idx):
    """A request without a model has this name."""
    idx.record("", "retain", "request", "http-400", 73.0)
    idx.mark_gone("", "http-404")
    with idx._lock:
        n = idx._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    assert n == 0
    assert idx.breaker_all() == {}


def test_ensure_model_makes_an_id_writable(idx):
    idx.ensure_model("seeded/model")
    idx.record("seeded/model", "retain", "probe", "ok", 100.0)
    s = idx.score("seeded/model", "retain")
    assert s is not None and s.n == 1


def test_production_route_never_creates_phantom_state(idx):
    """A name that no provider lists, through the router."""
    from model_mesh.opclass import probe_messages
    from model_mesh.router import Router, RouterConfig

    def transport(url, body, headers, timeout):
        return 404, {"error": "not found"}

    r = Router(idx, "http://up/v1", "k", RouterConfig(), transport=transport)
    res = r.route(["auto/nonexistent"], {"messages": []}, "retain",
                  probe_messages=probe_messages("retain"))
    assert not res.ok
    assert idx.breaker_all() == {}
    with idx._lock:
        n_samples = idx._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
        n_models = idx._conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
    assert n_samples == 0 and n_models == 0


# --- this computer can not look up the name

def _dns_error() -> urllib.error.URLError:
    return urllib.error.URLError(
        socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided, or not known")
    )


@pytest.mark.parametrize(
    "exc, want",
    [
        (_dns_error(), True),
        (urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")), False),
        (TimeoutError("The read operation timed out"), False),
        # Only the type and the number count, not the words.
        (urllib.error.URLError("upstream said: model not known"), False),
    ],
)
def test_local_resolver_predicate(exc, want):
    assert _is_local_resolver_failure(exc) is want


def _router(tmp_path, transport):
    idx = Index(tmp_path / "localfault.db")
    idx.sync_catalog("nim", {"real/model"})
    return idx, Router(idx, "http://up", "k", cfg=RouterConfig(), transport=transport)


def _samples(idx) -> int:
    with idx._lock:
        return idx._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]


def _transport_raising(exc):
    """Fails like the real one: through `_http_post`, which sorts the errors."""
    def transport(url, body, headers, budget):
        import model_mesh.router as _r
        real_open_url = _r.open_url
        _r.open_url = lambda *a, **k: (_ for _ in ()).throw(exc)
        try:
            return Router._http_post(_stub_self, url, body, headers, budget)
        finally:
            _r.open_url = real_open_url
    return transport


class _StubSelf:
    """`_http_post` needs no router."""


_stub_self = _StubSelf()


def test_dns_failure_records_nothing_against_the_model(tmp_path):
    idx, router = _router(tmp_path, _transport_raising(_dns_error()))
    router.dial("real/model", {"messages": [{"role": "user", "content": "hi"}]},
                "retain", "request")

    assert _samples(idx) == 0
    assert all(b.get("consec_fails", 0) == 0 for b in idx.breaker_all().values())


def test_real_network_failure_still_records(tmp_path):
    """Nobody listens there. That is a failure of the provider."""
    exc = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
    idx, router = _router(tmp_path, _transport_raising(exc))
    router.dial("real/model", {"messages": [{"role": "user", "content": "hi"}]},
                "retain", "request")

    assert _samples(idx) == 1


# --- this computer has no way to the network

import errno as _errno


def _route_error(en=_errno.ENETUNREACH) -> urllib.error.URLError:
    return urllib.error.URLError(OSError(en, "Network is unreachable"))


@pytest.mark.parametrize(
    "exc, want",
    [
        (_route_error(_errno.ENETUNREACH), True),
        (_route_error(_errno.EHOSTUNREACH), True),
        (_route_error(_errno.ENETDOWN), True),
        *([(_route_error(_errno.ECONNUNREACH), True)]
           if getattr(_errno, "ECONNUNREACH", None) is not None
           else []),  # not on every system
        (_dns_error(), True),
        (urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")), False),
        # These come from the other side.
        (urllib.error.URLError(ConnectionResetError(54, "Connection reset by peer")), False),
        (TimeoutError("The read operation timed out"), False),
    ],
)
def test_local_network_predicate(exc, want):
    from model_mesh.router import _is_local_network_failure
    assert _is_local_network_failure(exc) is want


def test_enetunreach_records_nothing_against_the_model(tmp_path):
    idx, router = _router(tmp_path, _transport_raising(_route_error()))
    router.dial("real/model", {"messages": [{"role": "user", "content": "hi"}]},
                "retain", "request")
    assert _samples(idx) == 0
    assert all(b.get("consec_fails", 0) == 0 for b in idx.breaker_all().values())


# --- the log

def test_breaker_transition_logs_a_warning(tmp_path, caplog):
    import logging
    idx = Index(tmp_path / "breakerlog.db")
    idx.sync_catalog("nim", {"m"})
    def t(url, body, headers, budget):
        return 503, {"error": "boom"}
    idx, router = _router(tmp_path, t)
    with caplog.at_level(logging.WARNING, logger="model_mesh.router"):
        for _ in range(3):
            router.dial("m", {"messages": [{"role": "user", "content": "hi"}]},
                        "retain", "request")
    assert any("breaker" in r.message.lower() or "breaker-transition" in r.getMessage().lower()
               for r in caplog.records)
    b = idx.breaker_get("m")
    assert b["state"] == "down"


# --- two providers, one folder

def test_a_model_that_a_second_provider_lists_too_moves_there(tmp_path):
    """Someone tries one provider, then writes another one into the settings. Both serve some of
    the same models."""
    index = Index(tmp_path / "two.db")
    index.sync_catalog("first", {"v/shared", "v/only-first"})
    index.mark_gone("v/shared", "http-404")
    assert index.sync_catalog("second", {"v/shared", "v/new"})["new"] == ["v/new", "v/shared"]
    assert sorted(index.live_models("second")) == ["v/new", "v/shared"]
    assert index.live_models("first") == ["v/only-first"]
    assert index.breaker_get("v/shared")["state"] == "healthy"
