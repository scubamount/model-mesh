"""A discovery pass renews evidence before it is too old, and the oldest first."""

from __future__ import annotations

import os
import tempfile
import time

from model_mesh.discovery import discover, REFRESH_MARGIN
from model_mesh.index import Index
from tests.test_stale_evidence_reprobe_fixtures import (
    PROVIDER,
    FRESH,
    STALE,
    NEVER,
    ALIASES,
    FakeRouter,
    build_index,
)


def test_stale_evidence_model_is_repolled() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        idx = build_index(tmp)
        router = FakeRouter()

        import model_mesh.discovery as disc

        orig = disc.fetch_catalog
        try:
            disc.fetch_catalog = lambda base, key, timeout=30.0: {FRESH, STALE, NEVER}
            discover(
                idx, router, PROVIDER, "http://x", "k", ALIASES,
                probe_new=True, log=lambda *a, **k: None,
            )
        finally:
            disc.fetch_catalog = orig

        probed = {m for m, _ in router.probed}
        assert STALE in probed


def test_never_sampled_model_is_probed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        idx = build_index(tmp)
        router = FakeRouter()

        import model_mesh.discovery as disc

        orig = disc.fetch_catalog
        try:
            disc.fetch_catalog = lambda base, key, timeout=30.0: {FRESH, STALE, NEVER}
            discover(
                idx, router, PROVIDER, "http://x", "k", ALIASES,
                probe_new=True, log=lambda *a, **k: None,
            )
        finally:
            disc.fetch_catalog = orig

        probed = {m for m, _ in router.probed}
        assert NEVER in probed


def test_fresh_evidence_model_is_skipped() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        idx = build_index(tmp)
        router = FakeRouter()

        import model_mesh.discovery as disc

        orig = disc.fetch_catalog
        try:
            disc.fetch_catalog = lambda base, key, timeout=30.0: {FRESH, STALE, NEVER}
            discover(
                idx, router, PROVIDER, "http://x", "k", ALIASES,
                probe_new=True, log=lambda *a, **k: None,
            )
        finally:
            disc.fetch_catalog = orig

        probed = {m for m, _ in router.probed}
        assert FRESH not in probed


def test_boundary_fixture_still_scores_today() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        idx = Index(os.path.join(tmp, "boundary.db"))
        near = "boundary/expires-in-minutes"
        idx.sync_catalog(PROVIDER, {near})
        idx.record(near, "retain", "probe", "ok", 3000.0)
        now = time.time()
        idx._conn.execute(
            "UPDATE samples SET ts=? WHERE model_id=?",
            (now - (3600 * 24 * 0.99), near),
        )
        idx._conn.commit()
        assert idx.score(near, "retain") is not None


def test_about_to_expire_model_is_repolled_before_expiry(tmp_path) -> None:
    """It still counts now, but not until the next pass."""
    import model_mesh.discovery as disc

    idx = Index(tmp_path / "boundary-discover.db")
    near = "boundary/expires-in-minutes"
    idx.sync_catalog(PROVIDER, {near})
    idx.record(near, "retain", "probe", "ok", 3000.0)
    now = time.time()
    idx._conn.execute(
        "UPDATE samples SET ts=? WHERE model_id=?",
        (now - (3600 * 24 * 0.99), near),
    )
    idx._conn.commit()

    router = FakeRouter()
    orig = disc.fetch_catalog
    try:
        disc.fetch_catalog = lambda base, key, timeout=30.0: {near}
        discover(
            idx, router, PROVIDER, "http://x", "k", ALIASES,
            probe_new=True, log=lambda *a, **k: None,
        )
    finally:
        disc.fetch_catalog = orig

    probed = {m for m, _ in router.probed}
    assert near in probed


def test_refresh_margin_is_strictly_inside_window() -> None:
    assert 0.0 < REFRESH_MARGIN < 1.0


def test_stale_model_scores_none() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        idx = build_index(tmp)
        assert idx.score(STALE, "retain") is None


def test_fresh_model_scores_non_none() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        idx = build_index(tmp)
        assert idx.score(FRESH, "retain") is not None


def test_budget_ordering_prefers_oldest_not_first_alpha() -> None:
    """In the order of names, the limit would always stop before the same models."""
    import model_mesh.discovery as disc

    with tempfile.TemporaryDirectory() as tmp:
        idx = Index(os.path.join(tmp, "ord.db"))
        early, late = "aaa/alphabetically-first", "zzz/oldest-evidence"
        idx.sync_catalog(PROVIDER, {early, late})
        now = time.time()
        idx.record(early, "retain", "probe", "ok", 1000.0)
        idx.record(late, "retain", "probe", "ok", 1000.0)
        idx._conn.execute(
            "UPDATE samples SET ts=? WHERE model_id=?",
            (now - (3600 * 24 + 3600), early),
        )
        idx._conn.execute(
            "UPDATE samples SET ts=? WHERE model_id=?",
            (now - (3600 * 24 + 100000), late),
        )
        idx._conn.commit()

        router = FakeRouter()
        orig = disc.fetch_catalog
        try:
            disc.fetch_catalog = lambda base, key, timeout=30.0: {early, late}
            disc.discover(
                idx, router, PROVIDER, "http://x", "k", ALIASES,
                probe_new=True, max_probes=1, log=lambda *a, **k: None,
            )
        finally:
            disc.fetch_catalog = orig

        probed = {m for m, _ in router.probed}
        assert late in probed
        assert early not in probed
