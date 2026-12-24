"""All tries of one request have the same id in the index.

Without it, a failed try would look like a failed request.
"""

import sqlite3
import uuid

from model_mesh.index import Index


def _index(tmp_path):
    return Index(str(tmp_path / "t.db"))


def test_record_persists_request_id(tmp_path):
    idx = _index(tmp_path)
    rid = uuid.uuid4().hex
    idx.ensure_model("m/a")
    idx.record("m/a", "retain", "request", "http-598", 90000.0, request_id=rid)
    idx.ensure_model("m/b")
    idx.record("m/b", "retain", "request", "ok", 1200.0, request_id=rid)

    rows = idx._conn.execute(
        "SELECT model_id, status, request_id FROM samples ORDER BY id"
    ).fetchall()
    assert [r[2] for r in rows] == [rid, rid]


def test_one_failed_attempt_does_not_make_a_failed_request(tmp_path):
    idx = _index(tmp_path)
    rid = uuid.uuid4().hex
    # One request: the first model fails, the second one answers.
    idx.ensure_model("m/slow")
    idx.record("m/slow", "retain", "request", "http-598", 90000.0, request_id=rid)
    idx.ensure_model("m/fast")
    idx.record("m/fast", "retain", "request", "ok", 900.0, request_id=rid)
    # Another request at the same time. It goes the same way.
    rid2 = uuid.uuid4().hex
    idx.ensure_model("m/slow")
    idx.record("m/slow", "retain", "request", "http-598", 90000.0, request_id=rid2)
    idx.ensure_model("m/fast")
    idx.record("m/fast", "retain", "request", "ok", 950.0, request_id=rid2)

    rows = idx._conn.execute(
        "SELECT request_id, SUM(status='ok') FROM samples"
        " WHERE request_id IS NOT NULL GROUP BY request_id"
    ).fetchall()
    assert len(rows) == 2
    assert all(r[1] >= 1 for r in rows)

    # Half of the tries failed, and no request did.
    total = idx._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    failed = idx._conn.execute("SELECT COUNT(*) FROM samples WHERE status!='ok'").fetchone()[0]
    assert failed / total == 0.5
    assert len(rows) == 2 and all(r[1] >= 1 for r in rows)


def test_migration_adds_column_to_existing_db(tmp_path):
    """A file without the column gets it and keeps its rows."""
    db = tmp_path / "legacy.db"
    con = sqlite3.connect(str(db))
    con.executescript(
        "CREATE TABLE samples ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " model_id TEXT NOT NULL, ts REAL NOT NULL, op_class TEXT NOT NULL,"
        " source TEXT NOT NULL, latency_ms REAL, status TEXT NOT NULL,"
        " payload_chars INTEGER);"
    )
    con.execute(
        "INSERT INTO samples (model_id, ts, op_class, source, latency_ms, status)"
        " VALUES ('legacy/m', 1.0, 'retain', 'request', 10.0, 'ok')"
    )
    con.commit()
    con.close()

    idx = Index(str(db))
    cols = {r[1] for r in idx._conn.execute("PRAGMA table_info(samples)")}
    assert "request_id" in cols

    kept = idx._conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    assert kept == 1
    legacy_rid = idx._conn.execute(
        "SELECT request_id FROM samples WHERE model_id='legacy/m'"
    ).fetchone()[0]
    assert legacy_rid is None
