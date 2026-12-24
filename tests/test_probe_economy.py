"""Which models a discovery pass tests: the largest ones, and none that never answers.

Each test is a request with the user's key. A model without a success is left alone for
a week. Then it gets one test again.
"""

from __future__ import annotations

import time

import pytest

from model_mesh.discovery import DORMANT_AFTER_S, discover
from model_mesh.index import SCORE_WINDOW_S, Index, OK
from model_mesh.router import Router


class FakeRouter:
    """Notes what was tested. A pass writes a record, like the real router."""

    def __init__(self, index: Index, verdict=("pass", "")):
        self.index = index
        self.probed = []
        self._verdict = verdict

    def probe_verdict(self, mid, oc, messages, timeout=None):
        self.probed.append((mid, oc))
        if self._verdict[0] == "pass":
            self.index.record(mid, oc, "probe", OK, 900.0)
        return self._verdict


CATALOG = [
    "nvidia/nemotron-3-ultra-550b-a55b",   # tier 5
    "openai/gpt-oss-120b",                 # tier 5
    "meta/llama-3.1-70b-instruct",         # tier 4
    "google/gemma-4-31b-it",               # tier 3
    "openai/gpt-oss-20b",                  # tier 3
    "nvidia/nvidia-nemotron-nano-9b-v2",   # tier 2
    "meta/llama-3.1-8b-instruct",          # tier 2
    "meta/llama-3.2-3b-instruct",          # tier 1
    "meta/llama-3.2-1b-instruct",          # tier 1
]

ALIASES = {"auto/retain": {"op_class": "retain", "include": [], "exclude": []}}


@pytest.fixture()
def index(tmp_path):
    idx = Index(tmp_path / "pe.db")
    idx.sync_catalog("nim", set(CATALOG))
    return idx


def _run(idx, router, **kw):
    return discover(
        idx, router, "nim", "http://unused.invalid/v1", "key", ALIASES,
        probe_new=True,
        fetch=lambda *a, **k: set(CATALOG),
        log=lambda *a, **k: None,
        **kw,
    )


def _seed_sample(idx, mid, status, age_s):
    """One record of this age."""
    with idx._lock:
        idx._conn.execute(
            "INSERT INTO samples (model_id, ts, op_class, source, latency_ms,"
            " status, payload_chars) VALUES (?,?,?,?,?,?,?)",
            (mid, time.time() - age_s, "retain", "probe", None, status, None),
        )
        idx._conn.commit()


def test_probe_top_n_probes_only_the_best_few(index):
    router = FakeRouter(index)
    _run(index, router, probe_top_n=3)
    assert len(router.probed) == 3, router.probed


def test_the_few_probed_are_the_strongest_not_the_alphabetical_first(index):
    router = FakeRouter(index)
    _run(index, router, probe_top_n=3)
    probed = {m for m, _ in router.probed}
    assert "meta/llama-3.2-1b-instruct" not in probed, probed
    assert "nvidia/nemotron-3-ultra-550b-a55b" in probed, probed


def test_probe_top_n_none_keeps_probing_everything(index):
    router = FakeRouter(index)
    _run(index, router, probe_top_n=None)
    assert len(router.probed) == len(CATALOG), len(router.probed)


def test_zero_successes_inside_the_window_is_skipped(index):
    """Being listed does not mean that it works."""
    mid = "openai/gpt-oss-120b"
    _seed_sample(index, mid, "http-404", 2 * 86400)
    router = FakeRouter(index)
    _run(index, router, probe_top_n=None)
    assert mid not in {m for m, _ in router.probed}, router.probed


def test_once_dormant_lane_is_rechecked_after_the_window_exactly_once(index):
    """That test writes a record, and the next week starts."""
    mid = "openai/gpt-oss-120b"
    _seed_sample(index, mid, "http-404", DORMANT_AFTER_S + 3600)

    router = FakeRouter(index)
    _run(index, router, probe_top_n=None)
    assert mid in {m for m, _ in router.probed}

    router2 = FakeRouter(index)
    _run(index, router2, probe_top_n=None)
    assert mid not in {m for m, _ in router2.probed}, router2.probed


def test_one_success_inside_the_window_rebutts_dormancy(index):
    """It failed, then it answered. That is too long ago for the order, so it is tested."""
    mid = "openai/gpt-oss-120b"
    _seed_sample(index, mid, "http-500", 5 * 86400)
    _seed_sample(index, mid, OK, 4 * 86400)
    router = FakeRouter(index)
    _run(index, router, probe_top_n=None)
    assert mid in {m for m, _ in router.probed}, router.probed


@pytest.mark.parametrize("code", [401, 403])
def test_a_pass_with_a_wrong_key_does_not_count_as_a_try(index, code):
    """The service can start before the key is there."""
    good = (200, {"choices": [{"message": {"content": '{"facts": ["x"]}'}}]})
    answers = [(code, {"error": "unauthorized"})]
    router = Router(index, "http://up", "k", transport=lambda *a: answers[-1])
    _run(index, router)
    answers.append(good)
    assert set(_run(index, router)["probed"]) == set(CATALOG)


def test_a_never_sampled_model_is_unknown_not_dormant(index):
    router = FakeRouter(index)
    _run(index, router, probe_top_n=None)
    assert len(router.probed) == 9, router.probed


def test_scoring_window_and_dormancy_window_leave_a_probeable_gap():
    """Otherwise a failed model would always be either too fresh or too long without a success."""
    assert SCORE_WINDOW_S < DORMANT_AFTER_S
