"""A scoring round: ask the largest models of each alias a test question.

Evidence is good for a day. An alias without requests of its own would lose it, and
a round renews it. The results are recorded like those of any other request.
"""

import logging

from .opclass import DEFAULT_OP_CLASS, probe_messages
from .quality import largest_first

log = logging.getLogger("model_mesh.scorer")


def run_score_pass(cfg: dict, router, candidates_for, top_n: int = 6) -> dict:
    """Test the top_n largest models of every alias once: {alias: {model: verdict}}. A
    failure never ends the round, or the aliases after it would stay without evidence."""
    provider = (cfg.get("provider") or {}).get("name", "nim")
    overrides = (cfg.get("router") or {}).get("tier_overrides")
    out: dict = {}
    for alias, acfg in (cfg.get("aliases") or {}).items():
        op_class = acfg.get("op_class", DEFAULT_OP_CLASS)
        try:
            candidates = largest_first(
                candidates_for(None, provider, acfg, alias), overrides)[:top_n]
        except Exception as e:
            log.warning("score-pass: candidates failed alias=%s: %s", alias, e)
            continue
        messages = probe_messages(op_class)
        verdicts: dict = {}
        for mid in candidates:
            try:
                verdict, _ = router.probe_verdict(mid, op_class, messages)
            except Exception as e:            # go on with the next model
                verdict = "error"
                log.warning("score-pass probe failed alias=%s model=%s: %s",
                            alias, mid, e)
            verdicts[mid] = verdict
        out[alias] = verdicts
        log.info("score-pass alias=%s op_class=%s verdicts=%s",
                 alias, op_class, verdicts)
    return out
