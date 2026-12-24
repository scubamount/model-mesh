"""A try without any time left never reaches the provider."""

import time

from model_mesh.router import Router, RouterConfig

from tests.test_router import index  # noqa: F401

HANG = (599, {"error": "timeout"})


def _router(index, grants, **cfg):
    def transport(url, body, headers, timeout):
        grants.append(timeout)
        return HANG
    return Router(index, "http://up/v1", "k", RouterConfig(**cfg),
                  transport=transport)


def test_explicit_zero_timeout_is_not_promoted_to_the_full_request_timeout(index):
    """0 seconds left is not the same as no limit given."""
    index.ensure_model("m-a")
    grants: list[float] = []
    r = _router(index, grants)

    payload, att = r.dial("m-a", {"messages": []}, "retain",
                          source="request", timeout=0.0)

    assert grants == []
    assert payload is None and att.status == "skipped-budget", vars(att)


def test_negative_timeout_never_reaches_the_transport(index):
    index.ensure_model("m-a")
    grants: list[float] = []
    r = _router(index, grants)

    r.dial("m-a", {"messages": []}, "retain", source="request", timeout=-5.0)

    assert grants == []


def test_a_refused_grant_writes_no_sample(index):
    """The time ran out for our reason, so it must not count against the model."""
    index.ensure_model("m-a")
    r = _router(index, [])

    r.dial("m-a", {"messages": []}, "retain", source="request", timeout=0.0)

    assert index.score("m-a", "retain") is None


def test_probe_verdict_zero_timeout_is_busy_not_a_full_dial(index):
    """`busy` means that the next pass tries again."""
    index.ensure_model("m-a")
    grants: list[float] = []
    r = _router(index, grants)

    verdict, _ = r.probe_verdict("m-a", "retain",
                                 [{"role": "user", "content": "p"}], timeout=0.0)

    assert grants == []
    assert verdict == "busy", verdict


def test_none_timeout_still_means_the_op_class_default(index):
    index.ensure_model("m-a")
    grants: list[float] = []
    r = _router(index, grants)

    r.dial("m-a", {"messages": []}, "retain", source="request", timeout=None)

    assert grants == [r.request_timeout("retain")], grants


def test_reprobe_probe_uses_the_grant_its_guard_checked(index):
    """The time that was checked is the time that is given. Here the clock jumps between the
    two."""
    models = [f"m-{i}" for i in range(3)]
    for m in models:
        index.ensure_model(m)
    grants: list[tuple[str, float]] = []

    def transport(url, body, headers, timeout):
        kind = "probe" if body.get("max_tokens") == 4096 else "request"
        grants.append((kind, timeout))
        return HANG

    r = Router(index, "http://up/v1", "k",
               RouterConfig(total_budget_s=280.0, request_timeout_s=135.0,
                            max_attempts=1),
               transport=transport)

    real_monotonic = time.monotonic
    offset = {"t": 0.0}
    real_pt = r.probe_timeout

    def probe_timeout_after_a_stall(op_class):
        offset["t"] += 10_000.0
        return real_pt(op_class)

    r.probe_timeout = probe_timeout_after_a_stall
    time.monotonic = lambda: real_monotonic() + offset["t"]
    try:
        r.route(models, {"messages": []}, "retain",
                probe_messages=[{"role": "user", "content": "p"}])
    finally:
        time.monotonic = real_monotonic

    probes = [g for k, g in grants if k == "probe"]
    assert probes
    floor = r.cfg.min_useful_dial_s
    assert all(g >= floor for g in probes)


def test_probe_uses_its_op_class_probe_timeout(index):
    """The long test questions of the memory lanes need their longer limit."""
    from model_mesh.config import DEFAULTS
    index.ensure_model("m-a")
    grants: list[float] = []
    r = _router(index, grants, **DEFAULTS["router"])
    by_oc = DEFAULTS["router"]["probe_timeout_s_by_op_class"]
    assert by_oc
    op_class, want = next(iter(by_oc.items()))
    assert want != DEFAULTS["router"]["probe_timeout_s"]

    r.probe_verdict("m-a", op_class, [{"role": "user", "content": "p"}])

    assert grants == [want]
