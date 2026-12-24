"""Only the last tries count. A model can recover or fail within minutes, and the average of
a day would hide it.
"""

import time

from model_mesh.index import SCORE_RECENT_N, Index


def _fill(index, model, op, status, n, t0):
    for i in range(n):
        # record() always writes the present time.
        with index._lock:
            index._conn.execute(
                "INSERT INTO samples (model_id, op_class, source, status,"
                " latency_ms, payload_chars, ts) VALUES (?,?,?,?,?,?,?)",
                (model, op, "test", status, 500.0, 10, t0 + i),
            )
            index._conn.commit()


def test_recovery_visible_within_recent_n(tmp_path):
    index = Index(tmp_path / "mesh.db")
    index.ensure_model("m")
    now = time.time()
    _fill(index, "m", "retain", "http-598", 100, now - 7200)   # two hours ago
    _fill(index, "m", "retain", "ok", SCORE_RECENT_N, now - 60)  # just now
    s = index.score("m", "retain")
    assert s is not None
    assert s.success_rate == 1.0
    assert s.n == SCORE_RECENT_N


def test_collapse_visible_within_recent_n(tmp_path):
    index = Index(tmp_path / "mesh.db")
    index.ensure_model("m")
    now = time.time()
    _fill(index, "m", "retain", "ok", 100, now - 7200)          # two hours ago
    _fill(index, "m", "retain", "http-429", SCORE_RECENT_N, now - 60)
    s = index.score("m", "retain")
    assert s is not None
    assert s.success_rate == 0.0


def test_staleness_bound_still_applies(tmp_path):
    index = Index(tmp_path / "mesh.db")
    index.ensure_model("m")
    _fill(index, "m", "retain", "ok", 50, time.time() - 200000)  # more than a day ago
    assert index.score("m", "retain") is None
