"""p95_all_ms counts the failures too. It shows what a try takes, and p95_ms what an answer
takes.
"""

from model_mesh.index import Index, OK


def _alternating(ix, mid="m", oc="retain"):
    for _ in range(4):
        ix.record(mid, oc, "request", OK, 61_000.0, 100)
        ix.record(mid, oc, "request", "http-598", 135_000.0, 0)


def _seed(ix, mid="m", oc="retain"):
    ix.ensure_model(mid)
    return ix


def test_p95_all_includes_timeout_latency(tmp_path):
    ix = _seed(Index(tmp_path / "mesh.db"))
    _alternating(ix)
    s = ix.score("m", "retain")
    assert s is not None
    assert s.p95_ms < 70_000
    assert s.p95_all_ms > 120_000


def test_p95_all_equals_p95_when_all_ok(tmp_path):
    ix = _seed(Index(tmp_path / "mesh.db"))
    for _ in range(6):
        ix.record("m", "retain", "request", OK, 5_000.0, 100)
    s = ix.score("m", "retain")
    assert s.p95_all_ms == s.p95_ms == 5_000.0


def test_all_fail_window_keeps_real_failure_latency(tmp_path):
    ix = _seed(Index(tmp_path / "mesh.db"))
    for _ in range(4):
        ix.record("m", "retain", "request", "http-598", 90_000.0, 0)
    s = ix.score("m", "retain")
    assert s.success_rate == 0.0
    assert s.p95_ms == 30_000.0      # stands for "no answer"
    assert s.p95_all_ms == 90_000.0  # what the tries took
