"""Which models an alias stands for, which of them a discovery pass tests, and what the
results do to the order.
"""

from __future__ import annotations

import pytest

from model_mesh.config import DEFAULTS, _NON_TEXT
from model_mesh.discovery import candidates_for, discover, eligible_for_alias
from model_mesh.index import Index


# Names from NVIDIA's list: models that chat, and models that do something else.
TEXT_MODELS = [
    "openai/gpt-oss-120b",
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "moonshotai/kimi-k2.6",
    "z-ai/glm-5.2",
    "mistralai/mistral-large-2-instruct",
    "mistralai/mistral-medium-3.5-128b",
    "deepseek-ai/deepseek-v4-pro",
    "meta/llama-3.1-70b-instruct",
    "google/gemma-4-31b-it",
    "minimaxai/minimax-m3",
    "stepfun-ai/step-3.7-flash",
    "writer/palmyra-creative-122b",
    "ibm/granite-3.0-8b-instruct",
]

NON_TEXT_MODELS = [
    "nvidia/nemotron-3-embed-1b",
    "nvidia/nv-embedqa-e5-v5",
    "snowflake/arctic-embed-l",
    "nvidia/llama-3.2-nv-embedqa-1b-v1",
    "meta/llama-3.2-90b-vision-instruct",
    "nvidia/llama-3.1-nemotron-nano-vl-8b-v1",
    "adept/fuyu-8b",
    "microsoft/kosmos-2",
    "nvidia/neva-22b",
    "nvidia/vila",
    "meta/llama-guard-4-12b",
    "nvidia/llama-3.1-nemoguard-8b-content-safety",
    "nvidia/nemotron-4-340b-reward",
    "nvidia/nemoretriever-parse",
    "nvidia/nvclip",
    "writer/palmyra-med-70b",
    "nvidia/riva-translate-4b-instruct",
    "google/diffusiongemma-26b-a4b-it",
]


@pytest.fixture()
def index(tmp_path):
    return Index(tmp_path / "t.db")


def _seed(index, models):
    index.sync_catalog("nim", set(models))
    return index


@pytest.mark.parametrize("model", TEXT_MODELS)
def test_text_models_are_admitted_to_the_retain_pool(model):
    """Also the new ones, which no list of good names could know."""
    cfg = DEFAULTS["aliases"]["auto/retain"]
    assert eligible_for_alias(model, cfg)


@pytest.mark.parametrize("model", NON_TEXT_MODELS)
def test_non_text_models_are_excluded(model):
    cfg = DEFAULTS["aliases"]["auto/retain"]
    assert not eligible_for_alias(model, cfg)


@pytest.mark.parametrize("model", [
    "whisper-large-v3", "gpt-4o-transcribe", "gpt-realtime", "gpt-image-1", "dall-e-3",
    "sora-2", "omni-moderation-latest", "Salesforce/Llama-Rank-V1", "BAAI/BGE-M3",
    "Qwen/Qwen3-Embedding-8B", "meta-llama/Llama-Guard-4-12B", "openai/gpt-oss-safeguard-20b",
    "black-forest-labs/FLUX.1-schnell", "mixedbread-ai/Mxbai-Rerank-Large-V2",
])
def test_non_text_models_of_other_providers_are_excluded(model):
    """A guard model answers every question, so the chat would end with it."""
    assert not eligible_for_alias(model, DEFAULTS["aliases"]["auto/chat"])


@pytest.mark.parametrize("model", [
    "meta-llama/Llama-3.3-70B-Instruct", "Qwen/Qwen3-Coder-480B-A35B-Instruct", "gpt-5.2",
    "NVIDIA/Nemotron-3-Nano-30B-A3B", "openrouter/quasar-alpha", "gemini-2.5-flash",
    "anthropic/claude-sonnet-4.5", "mistral-medium-latest", "deepseek-ai/DeepSeek-V3.2",
])
def test_text_models_of_other_providers_are_admitted(model):
    assert eligible_for_alias(model, DEFAULTS["aliases"]["auto/chat"])


def test_capital_letters_make_no_difference_in_a_pattern():
    model = "Vendor/Large-120B"
    for pattern in ("vendor/large-120b", "LARGE", "vendor/*b"):
        assert eligible_for_alias(model, {"include": [pattern]})
        assert not eligible_for_alias(model, {"exclude": [pattern]})


def test_no_alias_ships_an_include_whitelist():
    """A list of good names would be out of date with the next model."""
    for alias, cfg in DEFAULTS["aliases"].items():
        assert not cfg.get("include")


def test_operator_can_still_pin_a_pool_explicitly():
    cfg = {"include": ["gpt-oss"], "exclude": []}
    assert eligible_for_alias("openai/gpt-oss-120b", cfg)
    assert not eligible_for_alias("moonshotai/kimi-k2.6", cfg)


def test_candidates_for_does_not_truncate(index):
    """The list has no order here, so a cut would drop any model, also the best one."""
    _seed(index, TEXT_MODELS)
    cfg = DEFAULTS["aliases"]["auto/retain"]
    full = candidates_for(index, "nim", cfg)
    capped = candidates_for(index, "nim", cfg, cap=3)
    assert len(full) == len(TEXT_MODELS)
    assert capped == full


def test_ranked_then_capped_keeps_the_best_model(index):
    from model_mesh.index import OK
    from model_mesh.router import Router, RouterConfig

    _seed(index, TEXT_MODELS)
    best = TEXT_MODELS[-1]  # last in insertion order
    for _ in range(5):
        index.ensure_model(best)
        index.record(best, "retain", "request", OK, 900.0, 100)
    for m in TEXT_MODELS[:3]:
        for _ in range(5):
            index.ensure_model(m)
            index.record(m, "retain", "request", OK, 25_000.0, 100)

    router = Router(index, "https://x/v1", "k", RouterConfig())
    pool = candidates_for(index, "nim", DEFAULTS["aliases"]["auto/retain"])
    top = router.ranked(pool, "retain")[:3]
    assert best in top


def test_discovery_probes_unproven_models_not_just_new_ones(index, monkeypatch):
    """What counts is the missing evidence, not when the model came into the list."""
    _seed(index, TEXT_MODELS)          # now all are new
    report_new = index.sync_catalog("nim", set(TEXT_MODELS))["new"]
    assert report_new == []

    probed: list[tuple[str, str]] = []

    class FakeRouter:
        def probe_verdict(self, mid, oc, msgs):
            probed.append((mid, oc))
            return "pass", ""

    monkeypatch.setattr("model_mesh.discovery.fetch_catalog",
                        lambda *a, **k: set(TEXT_MODELS))
    discover(index, FakeRouter(), "nim", "https://x/v1", "k",
             {"auto/retain": DEFAULTS["aliases"]["auto/retain"]},
             log=lambda *a: None)

    assert probed
    assert {m for m, _ in probed} == set(TEXT_MODELS)


def test_discovery_does_not_reprobe_models_that_have_evidence(index, monkeypatch):
    """Each test is a request with the user's key."""
    from model_mesh.index import OK

    _seed(index, TEXT_MODELS)
    for m in TEXT_MODELS:
        index.ensure_model(m)
        index.record(m, "retain", "request", OK, 1000.0, 100)

    probed = []

    class FakeRouter:
        def probe_verdict(self, mid, oc, msgs):
            probed.append(mid)
            return "pass", ""

    monkeypatch.setattr("model_mesh.discovery.fetch_catalog",
                        lambda *a, **k: set(TEXT_MODELS))
    discover(index, FakeRouter(), "nim", "https://x/v1", "k",
             {"auto/retain": DEFAULTS["aliases"]["auto/retain"]},
             log=lambda *a: None)

    assert probed == []


def test_probe_budget_bounds_a_single_pass(index, monkeypatch):
    _seed(index, TEXT_MODELS)
    probed = []

    class FakeRouter:
        def probe_verdict(self, mid, oc, msgs):
            probed.append(mid)
            return "pass", ""

    monkeypatch.setattr("model_mesh.discovery.fetch_catalog",
                        lambda *a, **k: set(TEXT_MODELS))
    discover(index, FakeRouter(), "nim", "https://x/v1", "k",
             {"auto/retain": DEFAULTS["aliases"]["auto/retain"]},
             max_probes=3, log=lambda *a: None)

    assert len(set(probed)) == 3


def test_non_text_filter_entries_are_anchored_enough():
    """`-med` would also fit `mistral-medium`."""
    cfg = {"include": [], "exclude": _NON_TEXT}
    for model in TEXT_MODELS:
        assert eligible_for_alias(model, cfg)


# --- busy or unusable

class _FakeAttempt:
    def __init__(self, status, detail=""):
        self.status = status
        self.detail = detail


def _router_returning(index, status, payload=None, detail=""):
    from model_mesh.router import Router, RouterConfig

    r = Router(index, "https://x/v1", "k", RouterConfig())
    r.dial = lambda *a, **k: (payload, _FakeAttempt(status, detail))
    return r


def test_timeout_is_busy_not_unusable(index):
    r = _router_returning(index, "http-598", None, "TimeoutError")
    verdict, _ = r.probe_verdict("meta/llama-3.1-70b-instruct", "retain", [])
    assert verdict == "busy"


def test_rate_limit_is_busy_not_unusable(index):
    r = _router_returning(index, "http-429", None, "Too Many Requests")
    verdict, _ = r.probe_verdict("deepseek-ai/deepseek-v4-pro", "retain", [])
    assert verdict == "busy"


def test_server_error_is_busy_not_unusable(index):
    r = _router_returning(index, "http-500", None, "Already borrowed")
    verdict, _ = r.probe_verdict("nvidia/nemotron-3-super-120b-a12b", "retain", [])
    assert verdict == "busy"


def test_404_is_unusable_not_busy(index):
    """Listed, but not served."""
    r = _router_returning(index, "http-404", None, "Not Found")
    verdict, detail = r.probe_verdict("01-ai/yi-large", "retain", [])
    assert verdict == "unusable"
    assert "not servable" in detail


def test_busy_models_are_not_marked_gone(index, monkeypatch):
    _seed(index, TEXT_MODELS)

    class BusyRouter:
        def probe_verdict(self, mid, oc, msgs):
            return "busy", "http-598: timeout"

    monkeypatch.setattr("model_mesh.discovery.fetch_catalog",
                        lambda *a, **k: set(TEXT_MODELS))
    report = discover(index, BusyRouter(), "nim", "https://x/v1", "k",
                      {"auto/retain": DEFAULTS["aliases"]["auto/retain"]},
                      log=lambda *a: None)

    assert report["unusable"] == []
    assert set(report["deferred_busy"]) == set(TEXT_MODELS)
    assert len(index.live_models("nim")) == len(TEXT_MODELS)


def test_busy_models_are_reprobed_on_the_next_pass(index, monkeypatch):
    _seed(index, TEXT_MODELS)
    calls = []

    class FlakyRouter:
        def __init__(self):
            self.first = True

        def probe_verdict(self, mid, oc, msgs):
            calls.append(mid)
            return ("busy", "http-429") if self.first else ("pass", "")

    monkeypatch.setattr("model_mesh.discovery.fetch_catalog",
                        lambda *a, **k: set(TEXT_MODELS))
    router = FlakyRouter()
    alias = {"auto/retain": DEFAULTS["aliases"]["auto/retain"]}

    discover(index, router, "nim", "https://x/v1", "k", alias, log=lambda *a: None)
    first_round = len(calls)
    router.first = False
    discover(index, router, "nim", "https://x/v1", "k", alias, log=lambda *a: None)

    assert len(calls) > first_round


def test_unusable_404_is_marked_gone_once(index, monkeypatch):
    _seed(index, TEXT_MODELS)

    class GoneRouter:
        def probe_verdict(self, mid, oc, msgs):
            return "unusable", "not servable (http-404)"

    monkeypatch.setattr("model_mesh.discovery.fetch_catalog",
                        lambda *a, **k: set(TEXT_MODELS))
    report = discover(index, GoneRouter(), "nim", "https://x/v1", "k",
                      {"auto/retain": DEFAULTS["aliases"]["auto/retain"]},
                      log=lambda *a: None)

    assert set(report["unusable"]) == set(TEXT_MODELS)
    assert index.live_models("nim") == []


def test_probe_verdict_distinguishes_busy_from_unusable(index):
    assert _router_returning(index, "http-598").probe_verdict("m", "retain", [])[0] == "busy"
    assert _router_returning(index, "http-404").probe_verdict("m", "retain", [])[0] == "unusable"


# --- the order

def test_single_sample_does_not_outrank_a_proven_model(index):
    """The newcomer is slow, so the model with the good record stays first."""
    from model_mesh.index import OK
    from model_mesh.router import Router, RouterConfig

    for _ in range(20):
        index.ensure_model("nvidia/proven-31b")
        index.record("nvidia/proven-31b", "retain", "request", OK, 2_000.0, 12_000)
    index.ensure_model("nvidia/newcomer-31b")
    index.record("nvidia/newcomer-31b", "retain", "probe", OK, 44_000.0, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    order = r.ranked(["nvidia/newcomer-31b", "nvidia/proven-31b"], "retain")
    assert order[0] == "nvidia/proven-31b"


def test_newcomer_still_beats_an_unknown(index):
    """Otherwise no new model would ever come in."""
    from model_mesh.index import OK
    from model_mesh.router import Router, RouterConfig

    index.sync_catalog("nim", {"newcomer", "unknown"})
    index.ensure_model("newcomer")
    index.record("newcomer", "retain", "probe", OK, 400.0, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    order = r.ranked(["unknown", "newcomer"], "retain")
    assert order[0] == "newcomer"


def test_evidence_is_not_entitlement(index):
    """A long record does not help a model that has become slow."""
    from model_mesh.index import OK
    from model_mesh.router import Router, RouterConfig

    for _ in range(36):
        index.ensure_model("nvidia/incumbent-31b")
        index.record("nvidia/incumbent-31b", "retain", "request", OK, 44_000.0, 12_000)
    for _ in range(3):
        index.ensure_model("nvidia/challenger-31b")
        index.record("nvidia/challenger-31b", "retain", "request", OK, 2_500.0, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    order = r.ranked(["nvidia/incumbent-31b", "nvidia/challenger-31b"], "retain")
    assert order[0] == "nvidia/challenger-31b"


def test_a_failing_model_ranks_below_everything_measured_working(index):
    from model_mesh.index import OK
    from model_mesh.router import Router, RouterConfig

    for _ in range(20):
        index.ensure_model("nvidia/good-31b")
        index.record("nvidia/good-31b", "retain", "request", OK, 2_000.0, 12_000)
    for _ in range(20):
        index.ensure_model("nvidia/bad-31b")
        index.record("nvidia/bad-31b", "retain", "request", "http-500", None, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    order = r.ranked(["nvidia/bad-31b", "nvidia/good-31b"], "retain")
    assert order[0] == "nvidia/good-31b"
    # It is left out, which is more than being last.
    assert "nvidia/bad-31b" not in order


def test_quality_outranks_speed_at_equal_availability(index):
    from model_mesh.index import OK
    from model_mesh.router import Router, RouterConfig

    index.ensure_model("meta/llama-3.1-8b-instruct")
    index.record("meta/llama-3.1-8b-instruct", "retain", "probe", OK, 400.0, 12_000)
    index.ensure_model("openai/gpt-oss-120b")
    index.record("openai/gpt-oss-120b", "retain", "probe", OK, 3_000.0, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    order = r.ranked(["meta/llama-3.1-8b-instruct", "openai/gpt-oss-120b"], "retain")
    assert order[0] == "openai/gpt-oss-120b"


def test_ranking_has_resolution_across_a_latency_spread(index):
    """The names are in the reverse order, so a tie would show."""
    from model_mesh.index import OK
    from model_mesh.router import Router, RouterConfig

    ids = ["nvidia/a-slow-31b", "nvidia/b-mid-31b", "nvidia/c-fast-31b"]
    for mid, lat in zip(ids, (18_000.0, 6_000.0, 900.0)):
        index.ensure_model(mid)
        index.record(mid, "retain", "probe", OK, lat, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    order = r.ranked(list(ids), "retain")
    assert order == ["nvidia/c-fast-31b", "nvidia/b-mid-31b", "nvidia/a-slow-31b"]


# --- models that are gone

def test_404_model_still_listed_is_not_resurrected_every_pass(index):
    """Providers keep retired models in the list."""
    catalog = {"a/model", "b/model"}
    index.sync_catalog("nim", catalog)
    index.mark_gone("a/model", "http-404")
    assert "a/model" not in index.live_models("nim")

    report = index.sync_catalog("nim", catalog)
    assert "a/model" not in report["returned"]
    assert "a/model" not in index.live_models("nim")


def test_catalog_drop_model_returns_immediately_when_relisted(index):
    index.sync_catalog("nim", {"a/model", "b/model"})
    index.sync_catalog("nim", {"b/model"})           # a/model is gone
    assert "a/model" not in index.live_models("nim")

    report = index.sync_catalog("nim", {"a/model", "b/model"})  # and back
    assert "a/model" in report["returned"]
    assert "a/model" in index.live_models("nim")


def test_404_model_is_rechecked_after_the_recheck_window(index):
    """Providers also list models before they serve them."""
    import time as _t
    from model_mesh.index import EOL_RECHECK_S

    catalog = {"a/model"}
    index.sync_catalog("nim", catalog)
    index.mark_gone("a/model", "http-404")

    # As if more than a week had passed.
    with index._lock:
        index._conn.execute(
            "UPDATE models SET eol_at=? WHERE id=?",
            (_t.time() - EOL_RECHECK_S - 60, "a/model"),
        )
        index._conn.commit()

    report = index.sync_catalog("nim", catalog)
    assert "a/model" in report["returned"]


def test_vanished_model_is_still_retired(index):
    index.sync_catalog("nim", {"a/model", "b/model"})
    report = index.sync_catalog("nim", {"b/model"})
    assert "a/model" in report["eol"]
    assert index.live_models("nim") == ["b/model"]


# --- models that refuse

def test_reject_is_its_own_verdict_not_busy(index):
    """The next pass would get the same answer."""
    r = _router_returning(index, "http-400", None, "maximum context length")
    verdict, detail = r.probe_verdict("nvidia/nemotron-mini-4b-instruct", "retain", [])
    assert verdict == "rejected"
    assert "http-400" in detail


@pytest.mark.parametrize("status", ["http-400", "http-413", "http-422"])
def test_all_reject_codes_are_rejected_verdicts(index, status):
    r = _router_returning(index, status, None, "refused")
    verdict, _ = r.probe_verdict("some/model", "retain", [])
    assert verdict == "rejected"


def test_reject_status_sets_agree_across_modules():
    """The same set stands in two files."""
    from model_mesh.index import REJECT_STATUSES
    from model_mesh.router import REJECT_CODES, REJECT_STATUS_NAMES

    assert set(REJECT_STATUSES) == REJECT_STATUS_NAMES
    assert REJECT_STATUS_NAMES == {f"http-{c}" for c in REJECT_CODES}


def test_deterministically_rejecting_model_is_ineligible(index):
    """One refusal is enough. The success rule needs four tries, and this model would never get
    them."""
    from model_mesh.router import Router, RouterConfig

    mid = "nvidia/nemotron-mini-4b-instruct"
    index.ensure_model(mid)
    index.record(mid, "retain", "probe", "http-400", 267.0, 11653)
    r = Router(index, "https://x/v1", "k", RouterConfig())

    s = index.score(mid, "retain")
    assert s.n < RouterConfig().min_samples_for_floor
    assert not r.eligible(mid, "retain")


def test_thin_evidence_repeated_failure_is_ineligible(index):
    """Two failures out of three, before the success rule takes effect."""
    from model_mesh.router import Router, RouterConfig

    mid = "openai/gpt-oss-120b"
    index.ensure_model(mid)
    index.record(mid, "retain", "chat", "ok", 1740.0, 900)
    index.ensure_model(mid)
    index.record(mid, "retain", "chat", "http-500", 1740.0, 900)
    index.ensure_model(mid)
    index.record(mid, "retain", "chat", "http-500", 1740.0, 900)
    r = Router(index, "https://x/v1", "k", RouterConfig())

    s = index.score(mid, "retain")
    assert s.n < RouterConfig().min_samples_for_floor
    assert s.success_rate < 0.5
    assert not r.eligible(mid, "retain")


def test_thin_evidence_floor_spares_a_single_failure(index):
    from model_mesh.router import Router, RouterConfig

    mid = "nvidia/nemotron-3-super-120b-a12b"
    index.ensure_model(mid)
    index.record(mid, "retain", "chat", "http-500", 1200.0, 900)
    r = Router(index, "https://x/v1", "k", RouterConfig())

    assert r.eligible(mid, "retain")


def test_reject_is_scoped_to_the_op_class(index):
    """A model can refuse the requests of one lane and be the best in another."""
    from model_mesh.router import Router, RouterConfig

    mid = "nvidia/llama-3.3-nemotron-super-49b-v1"
    index.ensure_model(mid)
    index.record(mid, "retain", "request", "http-400", 300.0, 12618)
    index.ensure_model(mid)
    index.record(mid, "consolidation", "request", "ok", 35_000.0, 12000)
    r = Router(index, "https://x/v1", "k", RouterConfig())

    assert not r.eligible(mid, "retain")
    assert r.eligible(mid, "consolidation")


def test_a_later_success_rebuts_the_reject(index):
    from model_mesh.router import Router, RouterConfig

    mid = "some/model"
    index.ensure_model(mid)
    index.record(mid, "retain", "probe", "http-400", 250.0, 12000)
    r = Router(index, "https://x/v1", "k", RouterConfig())
    assert not r.eligible(mid, "retain")

    index.ensure_model(mid)
    index.record(mid, "retain", "request", "ok", 9_000.0, 12000)
    assert r.eligible(mid, "retain")


def test_reject_goes_stale_and_admits_a_retry(index):
    """Providers change what they serve."""
    import time as _t

    from model_mesh.index import REJECT_RECHECK_S

    mid = "some/model"
    index.ensure_model(mid)
    index.record(mid, "retain", "probe", "http-400", 250.0, 12000)
    with index._lock:
        index._conn.execute(
            "UPDATE samples SET ts=? WHERE model_id=?",
            (_t.time() - REJECT_RECHECK_S - 60, mid),
        )
        index._conn.commit()

    assert index.unrebutted_reject(mid, "retain") is None


def test_transient_failure_is_not_treated_as_a_reject(index):
    from model_mesh.router import Router, RouterConfig

    mid = "openai/gpt-oss-120b"
    index.ensure_model(mid)
    index.record(mid, "retain", "request", "http-503", 900.0, 12000)
    r = Router(index, "https://x/v1", "k", RouterConfig())
    assert index.unrebutted_reject(mid, "retain") is None
    assert r.eligible(mid, "retain")


# --- a good record

def test_proven_model_is_not_evicted_by_unproven_ones(index):
    """Eleven smaller and faster models with one answer each do not push it out of the first
    round."""
    from model_mesh.router import Router, RouterConfig

    proven = "nvidia/llama-3.3-nemotron-super-49b-v1"   # tier 4
    for _ in range(36):
        index.ensure_model(proven)
        index.record(proven, "consolidation", "request", "ok", 3_000.0, 12_000)

    s = index.score(proven, "consolidation")
    # Only the last 20 tries count.
    assert s.success_rate == 1.0 and s.n == 20
    assert s.p95_ms < RouterConfig().overload_p95_ms

    # Faster, but smaller.
    newcomers = [f"vendor/newcomer-{i:02d}-3b" for i in range(11)]
    for m in newcomers:
        index.ensure_model(m)
        index.record(m, "consolidation", "probe", "ok", 500.0, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    ranked = r.ranked([proven] + newcomers, "consolidation")

    assert ranked[0] == proven
    assert proven in ranked[:8]


def test_thin_evidence_still_cannot_outrank_a_better_proven_model(index):
    from model_mesh.router import Router, RouterConfig

    import random
    rnd = random.Random(5)
    for _ in range(20):
        index.ensure_model("openai/gpt-oss-120b")
        index.record("openai/gpt-oss-120b", "retain", "request", "ok",
                     rnd.uniform(3_000, 9_000), 12_000)
    index.ensure_model("meta/llama-3.1-8b-instruct")
    index.record("meta/llama-3.1-8b-instruct", "retain", "probe", "ok", 400.0, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    ranked = r.ranked(["meta/llama-3.1-8b-instruct", "openai/gpt-oss-120b"], "retain")
    assert ranked[0] == "openai/gpt-oss-120b"


def test_exact_ties_break_deterministically_not_by_insertion_order(index):
    """The name decides."""
    from model_mesh.router import Router, RouterConfig

    a, b = "nvidia/tie-one-31b", "nvidia/tie-two-31b"
    for mid in (a, b):
        for _ in range(10):
            index.ensure_model(mid)
            index.record(mid, "consolidation", "request", "ok", 5_000.0, 12_000)

    r = Router(index, "https://x/v1", "k", RouterConfig())
    forward = r.ranked([a, b], "consolidation")
    reverse = r.ranked([b, a], "consolidation")
    assert forward == reverse
