"""A discovery pass: read the provider's list again and test the largest models.

Which models exist is found out and not written down. A list in the settings
would be out of date with the next model.
"""

from __future__ import annotations

import fnmatch
import json
import time
import urllib.error
import urllib.request
from typing import Optional

from .index import SCORE_WINDOW_S, Index
from .opclass import DEFAULT_OP_CLASS, probe_messages
from .quality import largest_first
from .router import Router, hide_key, open_url

# As long as the waiting times of index.py after a 404 or a refusal.
DORMANT_AFTER_S = 7 * 86400.0

# Evidence is renewed at this part of its life. At 1.0, a pass that comes a minute
# early would leave it to run out, and the next pass comes hours later.
REFRESH_MARGIN = 0.8

assert 0.0 < REFRESH_MARGIN < 1.0, (
    f"REFRESH_MARGIN must be a fraction of SCORE_WINDOW_S strictly under 1.0 "
    f"(got {REFRESH_MARGIN}); at >= 1.0 discovery refreshes evidence no earlier "
    f"than it expires and a once-daily pass loses any lane it misses by seconds"
)


def fetch_catalog(base: str, api_key: str, timeout: float = 30.0) -> set[str]:
    """The names in the provider's list. Being listed does not mean that a model works:
    providers keep retired ones in the list."""
    url = base.rstrip("/") + "/models"
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {api_key}"}, method="GET"
    )
    try:
        with open_url(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        e.msg = hide_key(api_key, e.msg)
        raise
    return {m["id"] for m in data.get("data", [])}


def eligible_for_alias(model_id: str, alias_cfg: dict) -> bool:
    """Do the patterns of the alias allow this model? Without an `include`, every model
    that no `exclude` matches is allowed. Whether it can do the work is tested. Capital
    letters make no difference: each provider writes the names in its own way."""
    include = alias_cfg.get("include") or []
    exclude = alias_cfg.get("exclude") or []
    name = model_id.lower()

    def _match(pats: list[str]) -> bool:
        return any(p.lower() in name or fnmatch.fnmatchcase(name, p.lower()) for p in pats)

    if include and not _match(include):
        return False
    if exclude and _match(exclude):
        return False
    return True


def discover(
    index: Index,
    router: Router,
    provider: str,
    base: str,
    api_key: str,
    aliases: dict[str, dict],
    probe_new: bool = True,
    max_probes: Optional[int] = None,
    stale_after_s: float = SCORE_WINDOW_S * REFRESH_MARGIN,
    probe_top_n: Optional[int] = None,
    dormant_after_s: float = DORMANT_AFTER_S,
    tier_overrides: Optional[dict] = None,
    fetch=None,
    log=print,
) -> dict:
    """One pass. Returns what changed in the list and what the tests showed.

    It tests a model when its evidence is missing or will soon be too old, at most
    `max_probes` models, and per alias only the `probe_top_n` that would be asked
    first. It skips models that never answered within `dormant_after_s`: a retired
    model can stay in the list for good. After that time they get one test again."""
    # Looked up here and not as a default, so that a test can replace it.
    live = (fetch or fetch_catalog)(base, api_key)
    report = index.sync_catalog(provider, live)
    for mid in report["new"]:
        log(f"[mesh-discover] NEW  {mid}")
    for mid in report["eol"]:
        log(f"[mesh-discover] EOL  {mid} (catalog-drop)")
    for mid in report["returned"]:
        log(f"[mesh-discover] BACK {mid} (reappeared after EOL)")

    probed: dict[str, dict[str, str]] = {}
    unusable: list[str] = []
    deferred: list[str] = []
    rejected: list[str] = []
    if probe_new:
        # Old evidence counts as missing. If one test were enough for good, a model without
        # requests would never come back into the order.
        stale_cutoff = time.time() - stale_after_s
        op_classes_needed: dict[str, list[str]] = {}
        dormant_skipped: list[str] = []
        for alias, cfg in aliases.items():
            oc = cfg.get("op_class", DEFAULT_OP_CLASS)
            pool = candidates_for(index, provider, cfg)
            if probe_top_n is not None:
                pool = largest_first(pool, tier_overrides)[:probe_top_n]
            for mid in pool:
                if index.last_sample_ts(mid, oc) > stale_cutoff:
                    continue  # still good
                last_ts = index.last_sample_ts(mid, oc)
                ok_ts = index.last_success_ts(mid, oc)
                now = time.time()
                tried_recently = last_ts > 0.0 and (now - last_ts) < dormant_after_s
                worked_recently = ok_ts > 0.0 and (now - ok_ts) < dormant_after_s
                if tried_recently and not worked_recently:
                    if mid not in dormant_skipped:
                        dormant_skipped.append(mid)
                    continue
                op_classes_needed.setdefault(mid, [])
                if oc not in op_classes_needed[mid]:
                    op_classes_needed[mid].append(oc)
        for mid in dormant_skipped:
            log(f"[mesh-discover] DORMANT {mid} (no success in the last days, not probed)")

        budget = max_probes if max_probes is not None else len(op_classes_needed)
        # The oldest evidence first. In the order of names, the limit would always
        # stop before the same models.
        def _staleness_key(mid: str) -> tuple[float, str]:
            ts = min(index.last_sample_ts(mid, oc) for oc in op_classes_needed[mid])
            return (ts, mid)

        for mid in sorted(op_classes_needed, key=_staleness_key):
            if budget <= 0:
                log(f"[mesh-discover] probe budget exhausted, {mid} deferred to next pass")
                break
            ocs = op_classes_needed[mid]
            probed[mid] = {}
            for oc in ocs:
                verdict, detail = router.probe_verdict(mid, oc, probe_messages(oc))
                probed[mid][oc] = verdict
                log(f"[mesh-discover] PROBE {mid} [{oc}] -> {verdict}"
                    + (f" ({detail})" if detail else ""))
                # Listed, but not served.
                if verdict == "unusable" and "not servable" in detail:
                    index.mark_gone(mid, "http-404")
                    unusable.append(mid)
                    break
                # Says nothing about the model. The next pass tries again.
                if verdict == "busy":
                    deferred.append(mid)
                if verdict == "rejected":
                    rejected.append(mid)
            budget -= 1
    report["probed"] = probed
    report["unusable"] = unusable
    report["deferred_busy"] = deferred
    report["rejected"] = rejected
    return report


def candidates_for(
    index: Index, provider: str, alias_cfg: dict, cap: Optional[int] = None
) -> list[str]:
    """All models that the alias stands for. `cap` has no effect: the list is not
    sorted here, so a cut would drop any model, also the best one."""
    return [
        m for m in index.live_models(provider) if eligible_for_alias(m, alias_cfg)
    ]
