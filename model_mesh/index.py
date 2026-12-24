"""What is known about each model: a SQLite file.

Three tables: the models of the provider's list, one row for every try, and the
state of the breaker. A model that disappears is marked and not deleted. A real
request and a test question count the same.
"""

from __future__ import annotations

import os
import sqlite3
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id          TEXT PRIMARY KEY,        -- e.g. openai/gpt-oss-120b
    provider    TEXT NOT NULL,           -- e.g. nim
    first_seen  REAL NOT NULL,           -- unix ts of first catalog appearance
    last_seen   REAL NOT NULL,           -- unix ts of latest catalog appearance
    eol_at      REAL,                    -- set when it vanishes / 404s / 410s
    eol_reason  TEXT                     -- 'catalog-drop' | 'http-410' | 'http-404'
);
CREATE TABLE IF NOT EXISTS samples (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id     TEXT NOT NULL,
    ts           REAL NOT NULL,
    op_class     TEXT NOT NULL,          -- retain | consolidation | reflect | generic
    source       TEXT NOT NULL,          -- request | probe | discovery
    latency_ms   REAL,                   -- NULL when the call never returned
    status       TEXT NOT NULL,          -- 'ok' | 'http-429' | 'timeout' | 'parse-fail' | ...
    payload_chars INTEGER,
    request_id   TEXT                    -- the same for all tries of one request
);
CREATE INDEX IF NOT EXISTS idx_samples_model_ts ON samples (model_id, ts);
CREATE INDEX IF NOT EXISTS idx_samples_request ON samples (request_id);
CREATE TABLE IF NOT EXISTS breaker (
    model_id       TEXT PRIMARY KEY,
    state          TEXT NOT NULL DEFAULT 'healthy',  -- healthy|down|recovering|auth|gone
    consec_fails   INTEGER NOT NULL DEFAULT 0,
    cooldown_until REAL NOT NULL DEFAULT 0,
    cooldown_s     REAL NOT NULL DEFAULT 0,
    updated_at     REAL NOT NULL DEFAULT 0
);
"""

OK = "ok"

# Tries after which a model counts as well known. For tools that read this file.
CONFIDENT_N = 8

# The provider understood the request and refused it. The router has the same set,
# and a test compares them.
REJECT_STATUSES = ("http-400", "http-413", "http-422")

# The model answered, but not in the form that was asked for. It counts as a
# failure: if it counted as a success, the worst answers would come first.
FIDELITY_FAIL_STATUS = "fidelity-fail"

# After this time a model that refused gets one more try.
REJECT_RECHECK_S = 7 * 86400.0

# The same for a model that answered 404 or 410. It is often still in the list, so
# being listed is not enough to bring it back.
EOL_RECHECK_S = 7 * 86400.0

# Older evidence says nothing. Discovery renews it before this time is over.
SCORE_WINDOW_S = 86400.0

# And only the last tries count.
SCORE_RECENT_N = 20


@dataclass
class Score:
    """The evidence for one model in one lane. Four numbers and no combined one: see
    quality.py."""
    model_id: str
    p95_ms: float
    jitter: float         # stdev/median
    spike_rate: float
    success_rate: float
    n: int
    # The same with the failures, to show what a try can cost. No rule may use it:
    # a timeout is always longer than the limit that such a rule would have.
    p95_all_ms: float = 0.0


class Index:
    def __init__(self, db_path: str | Path):
        self.path = Path(os.path.expanduser(str(db_path)))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        # A file can lack request_id. The column has to be there before the schema
        # makes an index on it.
        has_samples = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='samples'"
        ).fetchone()
        if has_samples:
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(samples)")}
            if "request_id" not in cols:
                self._conn.execute("ALTER TABLE samples ADD COLUMN request_id TEXT")
                self._conn.commit()
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def sync_catalog(self, provider: str, live_ids: set[str]) -> dict:
        """Compare with the provider's list. `returned` are models that were gone and are
        back."""
        now = time.time()
        new, eol, returned = [], [], []
        with self._lock:
            cur = self._conn.execute(
                "SELECT id, eol_at, eol_reason FROM models WHERE provider = ?",
                (provider,),
            )
            known = {r[0]: (r[1], r[2]) for r in cur.fetchall()}
            for mid in sorted(live_ids):
                if mid not in known:
                    # Another provider may have listed it before. It moves here.
                    self._conn.execute(
                        "INSERT INTO models (id, provider, first_seen, last_seen)"
                        " VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET"
                        " provider=excluded.provider, last_seen=excluded.last_seen,"
                        " eol_at=NULL, eol_reason=NULL",
                        (mid, provider, now, now),
                    )
                    self._conn.execute("DELETE FROM breaker WHERE model_id=?", (mid,))
                    new.append(mid)
                else:
                    self._conn.execute(
                        "UPDATE models SET last_seen=? WHERE id=?", (now, mid)
                    )
                    eol_at, eol_reason = known[mid]
                    if eol_at is not None and (
                        eol_reason == "catalog-drop"
                        or (now - eol_at) >= EOL_RECHECK_S
                    ):
                        self._conn.execute(
                            "UPDATE models SET eol_at=NULL, eol_reason=NULL"
                            " WHERE id=?",
                            (mid,),
                        )
                        self._set_breaker_locked(mid, "healthy", 0, 0, 0)
                        returned.append(mid)
            for mid in set(known) - live_ids:
                # Gone from the list, and not marked yet.
                if known[mid][0] is None:
                    self._conn.execute(
                        "UPDATE models SET eol_at=?, eol_reason='catalog-drop'"
                        " WHERE id=?",
                        (now, mid),
                    )
                    self._set_breaker_locked(mid, "gone", 0, 0, now)
                    eol.append(mid)
            self._conn.commit()
        return {"new": new, "eol": eol, "returned": returned}

    def mark_gone(self, model_id: str, reason: str) -> None:
        """The provider does not serve this model. Only for models from its list: a client
        can send any name."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE models SET eol_at=COALESCE(eol_at, ?), eol_reason=?"
                " WHERE id=?",
                (now, reason, model_id),
            )
            if cur.rowcount == 0:
                return
            self._set_breaker_locked(model_id, "gone", 0, 0, now)
            self._conn.commit()

    def live_models(self, provider: Optional[str] = None) -> list[str]:
        """All models that are not gone."""
        q = "SELECT id FROM models WHERE eol_at IS NULL"
        args: tuple = ()
        if provider:
            q += " AND provider=?"
            args = (provider,)
        with self._lock:
            return [r[0] for r in self._conn.execute(q, args).fetchall()]

    def record(
        self,
        model_id: str,
        op_class: str,
        source: str,
        status: str,
        latency_ms: Optional[float],
        payload_chars: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> None:
        """One try. `request_id` is the same for all tries of one request. Names that
        are not in the provider's list leave no trace."""
        with self._lock:
            if not self._known_locked(model_id):
                return
            self._conn.execute(
                "INSERT INTO samples (model_id, ts, op_class, source, latency_ms,"
                " status, payload_chars, request_id) VALUES (?,?,?,?,?,?,?,?)",
                (model_id, time.time(), op_class, source, latency_ms, status,
                 payload_chars, request_id),
            )
            self._conn.commit()

    def _known_locked(self, model_id: str) -> bool:
        """Only while holding the lock."""
        return self._conn.execute(
            "SELECT 1 FROM models WHERE id=?", (model_id,)
        ).fetchone() is not None

    def ensure_model(self, model_id: str, provider: str = "nim") -> None:
        """Add a model without evidence. Tests use it."""
        now = time.time()
        with self._lock:
            if not self._known_locked(model_id):
                self._conn.execute(
                    "INSERT INTO models (id, provider, first_seen, last_seen)"
                    " VALUES (?,?,?,?)",
                    (model_id, provider, now, now),
                )
                self._conn.commit()

    def last_sample_ts(self, model_id: str, op_class: str) -> float:
        """When it was last tried in this lane, 0.0 if never."""
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(ts) FROM samples WHERE model_id=? AND op_class=?",
                (model_id, op_class),
            ).fetchone()
        return row[0] or 0.0

    def last_success_ts(self, model_id: str, op_class: str) -> float:
        """When it last answered in this lane, 0.0 if never."""
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(ts) FROM samples WHERE model_id=? AND op_class=?"
                " AND status=?",
                (model_id, op_class, OK),
            ).fetchone()
        return row[0] or 0.0

    def unrebutted_reject(
        self, model_id: str, op_class: str, recheck_s: float = REJECT_RECHECK_S
    ) -> Optional[float]:
        """When the model refused this kind of request (400, 413, 422), if that was the last
        thing it did. It would refuse again, and after one try there would never be the four
        that the success rule needs. After recheck_s it gets another chance."""
        return self._latest_unrebutted(model_id, op_class, REJECT_STATUSES, recheck_s)

    def _latest_unrebutted(
        self, model_id: str, op_class: str, statuses: tuple,
        recheck_s: float, need: int = 1,
    ) -> Optional[float]:
        """The time of the last sample, if the last `need` samples all have such a status."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, ts FROM samples WHERE model_id=? AND op_class=?"
                " ORDER BY ts DESC LIMIT ?",
                (model_id, op_class, need),
            ).fetchall()
        if len(rows) < need or any(r[0] not in statuses for r in rows):
            return None
        ts = rows[0][1]  # the newest
        if (time.time() - ts) >= recheck_s:
            return None  # long ago: one more try
        return ts

    def score(
        self, model_id: str, op_class: str, window_s: float = SCORE_WINDOW_S
    ) -> Optional[Score]:
        """The evidence from the last SCORE_RECENT_N tries within the window, or None. The
        number of tries is limited because a model can recover within minutes, and a whole
        day would hide it."""
        cutoff = time.time() - window_s
        with self._lock:
            rows = self._conn.execute(
                "SELECT latency_ms, status FROM samples"
                " WHERE model_id=? AND op_class=? AND ts>=?"
                " ORDER BY ts DESC LIMIT ?",
                (model_id, op_class, cutoff, SCORE_RECENT_N),
            ).fetchall()
        if not rows:
            return None
        oks = [r[0] for r in rows if r[1] == OK and r[0] is not None]
        all_lat = [r[0] for r in rows if r[0] is not None]
        p95_all = (sorted(all_lat)[max(0, int(len(all_lat) * 0.95) - 1)]
                   if all_lat else 30_000.0)
        n = len(rows)
        success_rate = len(oks) / n
        if not oks:
            # Only failures. 30 seconds stands for "no answer", since JSON has no infinity.
            return Score(model_id, 30_000.0, 1.0, 1.0, 0.0, n, p95_all)

        med = statistics.median(oks)
        p95 = sorted(oks)[max(0, int(len(oks) * 0.95) - 1)]
        jitter = (statistics.pstdev(oks) / med) if med > 0 else 1.0
        spikes = sum(1 for v in oks if v > 3 * med)
        spike_rate = spikes / len(oks)

        return Score(model_id, p95, round(jitter, 3),
                     round(spike_rate, 3), round(success_rate, 3), n, p95_all)

    def _set_breaker_locked(
        self, model_id: str, state: str, consec: int, cooldown_s: float,
        cooldown_until: float,
    ) -> None:
        self._conn.execute(
            "INSERT INTO breaker (model_id, state, consec_fails, cooldown_until,"
            " cooldown_s, updated_at) VALUES (?,?,?,?,?,?)"
            " ON CONFLICT(model_id) DO UPDATE SET state=excluded.state,"
            " consec_fails=excluded.consec_fails,"
            " cooldown_until=excluded.cooldown_until,"
            " cooldown_s=excluded.cooldown_s, updated_at=excluded.updated_at",
            (model_id, state, consec, cooldown_until, cooldown_s, time.time()),
        )

    def breaker_get(self, model_id: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT state, consec_fails, cooldown_until, cooldown_s"
                " FROM breaker WHERE model_id=?",
                (model_id,),
            ).fetchone()
        if row is None:
            return {"state": "healthy", "consec_fails": 0,
                    "cooldown_until": 0.0, "cooldown_s": 0.0}
        return {"state": row[0], "consec_fails": row[1],
                "cooldown_until": row[2], "cooldown_s": row[3]}

    def breaker_set(self, model_id: str, **fields) -> None:
        cur = self.breaker_get(model_id)
        cur.update(fields)
        with self._lock:
            self._set_breaker_locked(
                model_id, cur["state"], cur["consec_fails"],
                cur["cooldown_s"], cur["cooldown_until"],
            )
            self._conn.commit()

    def end_auth_rests(self) -> None:
        """For another key, which may do what the last one might not."""
        with self._lock:
            self._conn.execute("UPDATE breaker SET state='healthy', cooldown_until=0"
                               " WHERE state='auth'")
            self._conn.commit()

    def breaker_all(self) -> dict[str, dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT model_id, state, consec_fails, cooldown_until, cooldown_s"
                " FROM breaker"
            ).fetchall()
        return {
            r[0]: {"state": r[1], "consec_fails": r[2],
                   "cooldown_until": r[3], "cooldown_s": r[4]}
            for r in rows
        }
