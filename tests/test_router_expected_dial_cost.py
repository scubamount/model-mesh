"""Too slow, or just busy now and then? What an average try takes decides.

    success rate * p95 of the answers + failure rate * time limit

The model is left out when there is no time for a second full try after that. A few long
failures do not matter: each has cost the model a rest already.
"""

from __future__ import annotations

from model_mesh.index import Index, OK
from model_mesh.router import Router, RouterConfig


def _router(index, **cfg_kw):
    cfg = RouterConfig(**cfg_kw) if cfg_kw else RouterConfig()
    return Router(index, "http://up.example/v1", "k", cfg)


def _seed(index, mid, op, pattern):
    """One record for each (status, milliseconds)."""
    index.ensure_model(mid)
    for status, ms in pattern:
        index.record(mid, op, "request", status, ms, 100 if status == OK else 0)


TIMEOUT = "http-598"


def test_occasional_overload_stays_eligible(tmp_path):
    """17 of 20 answer, and the others take the whole time limit."""
    ix = Index(tmp_path / "mesh.db")
    pattern = [(OK, 40_000.0)] * 17 + [(TIMEOUT, 135_000.0)] * 3
    _seed(ix, "m", "reflect", pattern)
    r = _router(ix)
    assert r.eligible("m", "reflect") is True


def test_alternator_still_excluded(tmp_path):
    """Two of three fail, so the success rule leaves it out."""
    ix = Index(tmp_path / "mesh.db")
    pattern = []
    for _ in range(6):
        pattern += [(OK, 61_000.0), (TIMEOUT, 135_000.0), (TIMEOUT, 135_000.0)]
    _seed(ix, "m", "reflect", pattern)
    r = _router(ix)
    s = ix.score("m", "reflect")
    assert s is not None
    assert s.success_rate < 0.5, s.success_rate
    assert r.eligible("m", "reflect") is False


def test_slow_but_reliable_still_excluded(tmp_path):
    """It always answers, but then there is no time left for another model."""
    ix = Index(tmp_path / "mesh.db")
    _seed(ix, "m", "reflect", [(OK, 150_000.0)] * 20)
    r = _router(ix)
    assert r.eligible("m", "reflect") is False


def test_fast_and_reliable_eligible(tmp_path):
    ix = Index(tmp_path / "mesh.db")
    _seed(ix, "m", "reflect", [(OK, 5_000.0)] * 20)
    r = _router(ix)
    assert r.eligible("m", "reflect") is True


def test_lane_recovers_breadth(tmp_path):
    """Five models with different records. At least four stay in."""
    ix = Index(tmp_path / "mesh.db")
    records = {
        "ising":  ([(OK, 51_000.0)] * 20),
        "gemma":  ([(OK, 40_000.0)] * 17 + [(TIMEOUT, 135_000.0)] * 3),
        "gptoss": ([(OK, 5_400.0)] * 13 + [(TIMEOUT, 135_000.0)] * 7),
        "laguna": ([(OK, 101_000.0)] * 16 + [(TIMEOUT, 135_000.0)] * 4),
        "glm":    ([(OK, 74_700.0)] * 4 + [(TIMEOUT, 135_000.0)] * 3),
    }
    for mid, pattern in records.items():
        _seed(ix, mid, "reflect", pattern)
    r = _router(ix)
    ranked = r.ranked(list(records), "reflect")
    assert len(ranked) >= 4


def test_widening_does_not_change_ordering_rules(tmp_path):
    """Both have the same state and the same size, so the faster one comes first."""
    ix = Index(tmp_path / "mesh.db")
    _seed(ix, "ising", "reflect", [(OK, 51_000.0)] * 20)
    _seed(ix, "gemma", "reflect",
          [(OK, 40_000.0)] * 17 + [(TIMEOUT, 135_000.0)] * 3)
    r = _router(ix)
    ranked = r.ranked(["gemma", "ising"], "reflect")
    assert set(ranked) == {"gemma", "ising"}, ranked
    def _p95(m: str) -> float:
        s = ix.score(m, "reflect")
        assert s is not None
        return s.p95_ms

    assert ranked == sorted(ranked, key=_p95), ranked


def test_budget_scales_the_budget_floor(tmp_path):
    """The rule follows from the time of a request. It has no setting of its own."""
    ix = Index(tmp_path / "mesh.db")
    _seed(ix, "m", "reflect",
          [(OK, 30_000.0)] * 11 + [(TIMEOUT, 135_000.0)] * 9)
    assert _router(ix, total_budget_s=200.0).eligible("m", "reflect") is False
    assert _router(ix, total_budget_s=400.0).eligible("m", "reflect") is True
