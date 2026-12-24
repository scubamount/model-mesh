"""Sample data for test_stale_evidence_reprobe.py.

Each test makes an index of its own, because a discovery pass changes it.
"""

from __future__ import annotations

import os
import time

from model_mesh.discovery import SCORE_WINDOW_S
from model_mesh.index import Index


PROVIDER = "nim"

ALIASES = {"auto/retain": {"op_class": "retain", "include": [], "exclude": []}}

FRESH = "fresh/model"
STALE = "stale/model"
NEVER = "never/model"


class FakeRouter:
    """Notes what was tested. Every model passes."""

    def __init__(self) -> None:
        self.probed: list[tuple[str, str]] = []

    def probe_verdict(self, mid: str, oc: str, messages, timeout: float | None = None):
        self.probed.append((mid, oc))
        return ("pass", "")


def build_index(tmp) -> Index:
    """One model with fresh evidence, one whose evidence is too old, one without any."""
    idx = Index(os.path.join(tmp, "stale.db"))
    idx.sync_catalog(PROVIDER, {FRESH, STALE, NEVER})
    now = time.time()
    idx.record(FRESH, "retain", "request", "ok", 3000.0)
    idx.record(STALE, "retain", "probe", "ok", 3000.0)
    idx._conn.execute(
        "UPDATE samples SET ts=? WHERE model_id=?",
        (now - (SCORE_WINDOW_S + 3600), STALE),
    )
    idx._conn.commit()
    return idx
