"""The server: the OpenAI-style address, and pages that show what it does.

An alias such as `auto/chat` goes through the router. The full name of a model goes
to that model only. docs/api.md lists the addresses.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import load_config, resolve_api_key
from .discovery import candidates_for, discover, fetch_catalog
from .index import OK, Index
from .opclass import probe_messages
from .quality import (
    BUCKET_FAILING,
    BUCKET_HEALTHY,
    BUCKET_OVERLOADED,
    BUCKET_UNKNOWN,
    availability_bucket,
)
from .quality import tier as quality_tier
from .router import Router, RouterConfig
from .scorer import run_score_pass

_BUCKET_NAMES = {
    BUCKET_HEALTHY: "healthy",
    BUCKET_OVERLOADED: "overloaded",
    BUCKET_UNKNOWN: "unknown",
    BUCKET_FAILING: "failing",
}

logger = logging.getLogger("model_mesh.app")

# How long an answer proves that the alias works.
HEALTH_SERVE_WINDOW_S = 1800.0

CFG = load_config()
INDEX = Index(CFG["db_path"])


def _state_dir() -> Path:
    """The folder of mesh.db. The audit files are in it too."""
    return Path(CFG["db_path"]).expanduser().parent


def _api_key() -> str:
    return resolve_api_key(CFG["provider"]["api_key_env"])


ROUTER = Router(
    INDEX,
    CFG["provider"]["base_url"],
    _api_key,
    RouterConfig(**CFG.get("router", {})),
)
_DISCOVERY_LOCK = threading.Lock()
_SCORE_LOCK = threading.Lock()
# From the router and not from the settings, so /mesh/status shows what it uses.
_TIER_OVERRIDES = ROUTER.cfg.tier_overrides
_OVERLOAD_P95_MS = ROUTER.cfg.overload_p95_ms


def _score_audit(result: dict, duration_s: float, error: str = "") -> dict:
    """One line about a scoring round: when, how long, and how many models did what."""
    rec: dict = {"ts": time.time(), "duration_s": round(duration_s, 1)}
    if error:
        rec["error"] = error
    counts = {}
    for alias, verdicts in (result or {}).items():
        c: dict = {}
        for v in verdicts.values():
            c[v] = c.get(v, 0) + 1
        counts[alias] = c
    rec["aliases"] = counts
    return rec


async def _scoring_loop(sc: dict) -> None:
    """Scoring rounds on a timer, if the settings ask for them. An error waits for the next
    round and never stops the server. Every round writes a line to the audit file."""
    audit = _state_dir() / "audit" / "scoring.jsonl"
    await asyncio.sleep(sc.get("startup_delay_s", 10.0))
    while True:
        try:
            if _SCORE_LOCK.acquire(blocking=False):
                started = time.time()
                try:
                    result = await asyncio.get_running_loop().run_in_executor(
                        None, _score_once)
                    _audit(audit, _score_audit(result, time.time() - started))
                finally:
                    _SCORE_LOCK.release()
        except Exception as e:
            logger.exception("scheduled score pass failed; retrying next tick")
            _audit(audit, _score_audit({}, 0.0, f"{type(e).__name__}: {e}"))
        await asyncio.sleep(sc.get("interval_s", 1800))


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Start the timer with the server, and stop it with the server."""
    sc = CFG.get("scoring") or {}
    task = asyncio.create_task(_scoring_loop(sc)) if sc.get("enabled", False) else None
    app.state.scoring_task = task
    try:
        yield
    finally:
        if task is not None:
            task.cancel()


app = FastAPI(title="model-mesh", lifespan=_lifespan)


def _alias_cfg(model: str) -> dict | None:
    return CFG["aliases"].get(model)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model = (body.get("model") or "").strip()
    alias = _alias_cfg(model)

    # The router waits for the network. In a thread, so that the other addresses
    # still answer.
    if alias is None:
        payload, att = await asyncio.to_thread(
            ROUTER.dial, model, body, "generic", "request"
        )
        # An answer in the wrong form has a payload too, so look at the status.
        if payload is not None and att.status == OK:
            return JSONResponse(payload)
        return JSONResponse(
            {"error": "upstream failure", "attempt": vars(att)}, status_code=502
        )

    op_class = alias.get("op_class", "retain")
    pool = candidates_for(INDEX, CFG["provider"]["name"], alias)
    result = await asyncio.to_thread(
        ROUTER.route, pool, body, op_class, probe_messages(op_class)
    )
    _record_exclusions(model, op_class, len(pool), result)
    if result.ok:
        resp = JSONResponse(result.response)
        resp.headers["x-mesh-routed-model"] = result.model_id or ""
        resp.headers["x-mesh-attempts"] = str(len(result.attempts))
        return resp
    return JSONResponse(
        {
            "error": f"all candidates failed for {model}",
            "op_class": op_class,
            "reprobed": result.reprobed,
            "models_tried": [vars(a) for a in result.attempts],
        },
        status_code=503,
    )


@app.get("/v1/models")
async def models():
    data = [
        {"id": a, "object": "model", "owned_by": "model-mesh"}
        for a in CFG["aliases"]
    ]
    data += [
        {"id": m, "object": "model", "owned_by": CFG["provider"]["name"]}
        for m in INDEX.live_models(CFG["provider"]["name"])
    ]
    return {"object": "list", "data": data}


@app.get("/health")
async def health():
    """Can it answer, for each alias?

    healthy    the provider's list can be read, and a model is in the order
    degraded   no model is, but one answered in the last half hour, or nobody asked
    unhealthy  the list can not be read, or there were only failures"""
    problems: dict[str, str] = {}
    degraded: dict[str, str] = {}
    try:
        await asyncio.to_thread(
            fetch_catalog,
            CFG["provider"]["base_url"],
            _api_key(),
            10.0,
        )
    except Exception as e:  # noqa: BLE001
        problems["catalog"] = f"unreachable: {type(e).__name__}"

    now = time.time()
    for alias, cfg in CFG["aliases"].items():
        pool = candidates_for(INDEX, CFG["provider"]["name"], cfg)
        oc = cfg.get("op_class", "retain")
        if any(ROUTER.eligible(m, oc) for m in pool):
            continue
        last_ok = max(
            (INDEX.last_success_ts(m, oc) for m in pool), default=0.0
        )
        if now - last_ok <= HEALTH_SERVE_WINDOW_S:
            degraded[alias] = (
                f"no admitted candidate; last ok {now - last_ok:.0f}s ago "
                "(sweep backstop serving)"
            )
            continue
        last_attempt = max(
            (INDEX.last_sample_ts(m, oc) for m in pool), default=0.0
        )
        if now - last_attempt > HEALTH_SERVE_WINDOW_S:
            degraded[alias] = (
                "no admitted candidate and no traffic in "
                f"{HEALTH_SERVE_WINDOW_S:.0f}s (idle, servability unknown)"
            )
        else:
            problems[alias] = (
                "cannot serve: attempts in the last "
                f"{HEALTH_SERVE_WINDOW_S:.0f}s, none succeeded, "
                "and no eligible candidate"
            )

    if problems:
        return JSONResponse(
            {"status": "unhealthy", "problems": problems, "degraded": degraded},
            status_code=503)
    if degraded:
        return {"status": "degraded", "degraded": degraded}
    return {"status": "healthy"}


@app.get("/mesh/status")
async def mesh_status():
    """The order for each alias, and everything that led to it. The evidence is shown for
    all models and not only for those in the order: when none is, that is what you
    want to see."""
    out: dict = {"aliases": {}, "breaker": INDEX.breaker_all(),
                 "quota": ROUTER.quota_all()}
    for alias, cfg in CFG["aliases"].items():
        oc = cfg.get("op_class", "retain")
        pool = candidates_for(INDEX, CFG["provider"]["name"], cfg)
        ranked, excluded = ROUTER.ranked_with_reasons(pool, oc)
        scores = {}
        for m in pool:
            s = INDEX.score(m, oc)
            if s is not None:
                scores[m] = vars(s)
        rank_inputs = {
            m: {
                "tier": quality_tier(m, _TIER_OVERRIDES),
                "bucket": _BUCKET_NAMES[
                    availability_bucket(INDEX.score(m, oc), _OVERLOAD_P95_MS)
                ],
            }
            for m in pool
        }
        out["aliases"][alias] = {
            "op_class": oc,
            "pool_size": len(pool),
            "ranking": ranked[:10],
            # All of them, so that "far down" and "left out" can be told apart.
            "ranking_all": ranked,
            # Always None. Kept for readers of older versions.
            "max_candidates": None,
            "scores": scores,
            "rank_inputs": rank_inputs,
            "excluded": excluded,
            "excluded_by": _tally(excluded.values()),
            "timeouts": {
                "request_timeout_s": ROUTER.request_timeout(oc),
                "probe_timeout_s": ROUTER.probe_timeout(oc),
                "latency_ceiling_ms": ROUTER.cfg.latency_ceiling_ms(oc),
            },
        }
    return out


@app.get("/mesh/models")
async def mesh_models():
    live = INDEX.live_models(CFG["provider"]["name"])
    return {"live": live, "count": len(live), "breaker": INDEX.breaker_all()}


@app.post("/mesh/probe")
async def mesh_probe():
    """One discovery pass, and only one at a time. It leaves a line in the audit file also
    when it fails, because the job that calls it may have given up waiting."""
    if not _DISCOVERY_LOCK.acquire(blocking=False):
        return JSONResponse({"status": "already running"}, status_code=429)
    audit = _state_dir() / "audit" / "discovery.jsonl"
    started = time.time()
    try:
        _disc = CFG.get("discovery") or {}
        report = await asyncio.to_thread(
            discover,
            INDEX, ROUTER, CFG["provider"]["name"],
            CFG["provider"]["base_url"],
            _api_key(),
            CFG["aliases"],
            # By name, so that a new parameter can not take the place of another.
            probe_new=True,
            max_probes=_disc.get("max_probes_per_pass"),
            probe_top_n=_disc.get("probe_top_n"),
            tier_overrides=(CFG.get("router") or {}).get("tier_overrides") or {},
        )
        _audit(audit, {"ts": started, "ok": True,
                       "duration_s": round(time.time() - started, 1),
                       **{k: report.get(k) for k in
                          ("new", "eol", "returned", "probed")}})
        return report
    except Exception as e:  # noqa: BLE001
        _audit(audit, {"ts": started, "ok": False,
                       "duration_s": round(time.time() - started, 1),
                       "error": f"{type(e).__name__}: {e}"})
        raise
    finally:
        _DISCOVERY_LOCK.release()


def _score_once() -> dict:
    """One scoring round. The timer and /mesh/score both use this."""
    sc = CFG.get("scoring") or {}
    top_n = sc.get("probe_top_n", 6)
    return run_score_pass(
        CFG, ROUTER,
        lambda index, provider, alias_cfg, alias: candidates_for(
            INDEX, provider, alias_cfg),
        top_n=top_n,
    )


@app.post("/mesh/score")
async def mesh_score():
    """One scoring round now. Only one at a time, since all share the quota of one key."""
    sc = CFG.get("scoring") or {}
    if not sc.get("enabled", False):
        return JSONResponse(status_code=409,
                            content={"error": "scoring disabled (config: scoring.enabled)"})
    if not _SCORE_LOCK.acquire(blocking=False):
        return JSONResponse({"status": "already running"}, status_code=429)
    try:
        loop = asyncio.get_running_loop()
        scored = await loop.run_in_executor(None, _score_once)
        return {"scored": scored, "at": time.time()}
    finally:
        _SCORE_LOCK.release()


def _tally(reasons) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in reasons:
        out[r] = out.get(r, 0) + 1
    return out


_EXCLUSIONS_MAX_BYTES = 20 * 1024 * 1024


def _record_exclusions(alias: str, op_class: str, pool_size: int,
                       result) -> None:
    """One line for each request to an alias: which rule left out how many models, and how
    it ended. Only counts, no text. An error here must not fail the request."""
    path = _state_dir() / "audit" / "exclusions.jsonl"
    try:
        # One line for each request adds up, so there are two files of 20 MB at most.
        if path.is_file() and path.stat().st_size > _EXCLUSIONS_MAX_BYTES:
            path.replace(path.with_suffix(".jsonl.1"))
        _audit(path, {
            "ts": time.time(),
            "alias": alias,
            "op_class": op_class,
            "pool": pool_size,
            "ranked": pool_size - len(result.excluded),
            "excluded_by": _tally(result.excluded.values()),
            "ok": result.ok,
            "attempts": len(result.attempts),
            "swept": result.swept,
            "reprobed": result.reprobed,
        })
    except OSError:
        logger.exception("exclusions audit write failed")


def _audit(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")


@app.get("/mesh/exclusions")
async def mesh_exclusions(hours: float = 168.0):
    """How often each rule left a model out, for each alias. `failed_...` counts only the
    requests that failed. A rule that is rarely part of a failure costs nothing."""
    return await asyncio.to_thread(_summarise_exclusions, hours)


def _summarise_exclusions(hours: float) -> dict:
    cutoff = time.time() - hours * 3600.0
    path = _state_dir() / "audit" / "exclusions.jsonl"
    files = [p for p in (path.with_suffix(".jsonl.1"), path) if p.is_file()]
    per: dict = {}
    skipped = 0
    for f in files:
        with f.open() as fh:                    # line by line: it can be large
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    skipped += 1
                    continue
                # One broken line must not hide the others.
                if not isinstance(rec, dict) or not rec.get("alias"):
                    skipped += 1
                    continue
                if rec.get("ts", 0) < cutoff:
                    continue
                a = per.setdefault(rec["alias"], {
                    "requests": 0, "failed": 0, "excluded_by": {},
                    "failed_excluded_by": {}, "failed_requests_with": {},
                })
                failed = not rec.get("ok")
                a["requests"] += 1
                a["failed"] += failed
                for reason, n in (rec.get("excluded_by") or {}).items():
                    a["excluded_by"][reason] = a["excluded_by"].get(reason, 0) + n
                    if failed:
                        a["failed_excluded_by"][reason] = (
                            a["failed_excluded_by"].get(reason, 0) + n)
                        a["failed_requests_with"][reason] = (
                            a["failed_requests_with"].get(reason, 0) + 1)
    return {"hours": hours, "aliases": per, "skipped_lines": skipped}


@app.get("/mesh/discovery")
async def mesh_discovery(limit: int = 10):
    """The last passes, from the audit file."""
    path = _state_dir() / "audit" / "discovery.jsonl"
    if not path.is_file():
        return {"runs": [], "note": "no discovery has been recorded yet"}
    lines = path.read_text().strip().splitlines()[-limit:]
    return {"runs": [json.loads(x) for x in lines]}


def main() -> None:
    """Serve at the address in the settings, which is the only place that has it."""
    import uvicorn

    listen = CFG["listen"]
    uvicorn.run(
        app,
        host=listen["host"],
        port=int(listen["port"]),
        access_log=False,
    )


if __name__ == "__main__":
    main()
