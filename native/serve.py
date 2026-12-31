# SPDX-License-Identifier: Apache-2.0
"""Run the Blood handlers on the same ASGI server, state and transport as Python."""

import asyncio
import fnmatch
import json
import re
import string
import time as clock
import uuid
from urllib.parse import quote

from fastapi import Request
from fastapi.responses import JSONResponse, Response

import model_mesh.app as service
from model_mesh.opclass import (
    FIXED_FORM_OPS,
    check_fidelity,
    parse_content,
    probe_messages,
)
from model_mesh.index import SCORE_RECENT_N, SCORE_WINDOW_S
from model_mesh.quality import _PARAM_RE, _SIZE_WORDS, DEFAULT_TIER
from model_mesh.router import Attempt, RouteResult, diagnostic_text, hide_key, logger
from .build import _mesh


class Host:
    def __init__(self):
        self.router = service.ROUTER
        self.url = self.router.upstream_base + "/chat/completions"
        self.provider = service.CFG["provider"]["name"]
        self.aliases = service.CFG["aliases"]
        self.window = service.HEALTH_SERVE_WINDOW_S

    time = staticmethod(clock.time)
    monotonic = staticmethod(clock.monotonic)
    sleep = staticmethod(clock.sleep)
    dumps = staticmethod(json.dumps)
    keys = staticmethod(list)
    check_fidelity = staticmethod(check_fidelity)
    probe_messages = staticmethod(probe_messages)
    int = staticmethod(int)
    warning = staticmethod(logger.warning)
    error = staticmethod(logger.error)
    json_reply = staticmethod(JSONResponse)

    def samples(self, model, op):
        cutoff = clock.time() - SCORE_WINDOW_S
        index = self.router.index
        with index._lock:
            return index._conn.execute(
                "SELECT latency_ms, status FROM samples "
                "WHERE model_id=? AND op_class=? AND ts>=? ORDER BY ts DESC LIMIT ?",
                (model, op, cutoff, SCORE_RECENT_N),
            ).fetchall()

    @staticmethod
    def matches(name, patterns):
        return any(
            p.lower() in name or fnmatch.fnmatchcase(name, p.lower()) for p in patterns
        )

    @staticmethod
    def parameters(name):
        return max(map(float, _PARAM_RE.findall(name)), default=None)

    @staticmethod
    def word_tier(name):
        return next(
            (t for w, t in _SIZE_WORDS.items() if re.search(rf"\b{w}\b", name)),
            DEFAULT_TIER,
        )

    @staticmethod
    def fixed(op):
        return op in FIXED_FORM_OPS

    @staticmethod
    def name_order(pool):
        order = {name: i for i, name in enumerate(sorted(pool))}
        return [order[name] for name in pool]

    @staticmethod
    def request_id():
        return uuid.uuid4().hex

    @staticmethod
    def quote(model):
        return quote(model, safe=string.punctuation)

    @staticmethod
    def model_name(model):
        return str(model or "").strip()

    @staticmethod
    def without_nulls(message):
        return {k: v for k, v in message.items() if v is not None}

    @staticmethod
    def stream(data, headers):
        return Response(data, media_type="text/event-stream", headers=headers)

    @staticmethod
    def problem(status, message, evidence):
        return service._error(status, message, **evidence)

    @staticmethod
    def key_error():
        try:
            service._api_key()
        except ValueError as exc:
            return str(exc)

    @staticmethod
    def catalog(timeout):
        try:
            return None, service.fetch_catalog(
                service.CFG["provider"]["base_url"], service._api_key(), timeout
            )
        except Exception as exc:
            return type(exc).__name__, str(exc)

    @staticmethod
    def chars(body):
        return sum(len(str(m.get("content", ""))) for m in body["messages"])

    @staticmethod
    def detail(key, payload):
        return diagnostic_text(key, payload.get("error", payload.get("detail", "")))[
            :200
        ]

    @staticmethod
    def fidelity_fields(body, key, payload):
        messages = body["messages"] or [{}]
        return (
            diagnostic_text(key, messages[0].get("content")),
            diagnostic_text(key, messages[-1].get("content"))[-300:],
            hide_key(key, parse_content(payload) or ""),
        )

    def breaker(self, model, state, count, cooldown, until):
        self.router.index.breaker_set(
            model,
            state=state,
            consec_fails=count,
            cooldown_s=cooldown,
            cooldown_until=until,
        )

    def count_failures(self, model, count):
        self.router.index.breaker_set(model, consec_fails=count)

    def recover(self, model):
        self.router.index.breaker_set(model, state="recovering")

    @staticmethod
    def audit(
        model,
        op,
        size,
        excluded,
        attempts,
        ok,
        swept,
        reprobed,
        request_id,
        elapsed_ms,
        probe_dial_count,
        passed_probes,
    ):
        service._record_exclusions(
            model,
            op,
            size,
            RouteResult(
                excluded=excluded,
                attempts=[Attempt(**record) for record in attempts],
                ok=ok,
                swept=swept,
                reprobed=reprobed,
                request_id=request_id,
                elapsed_ms=elapsed_ms,
                probe_dial_count=probe_dial_count,
                passed_probes=passed_probes,
            ),
        )


async def chat(request: Request):
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        body = None
    return await asyncio.to_thread(_mesh.invoke, Host(), body)


async def health():
    return await asyncio.to_thread(_mesh.invoke, Host())


def install():
    app = service.app
    replacements = {"/v1/chat/completions": (chat, "POST"), "/health": (health, "GET")}
    app.router.routes[:] = [r for r in app.router.routes if r.path not in replacements]
    for path, (handler, method) in replacements.items():
        app.add_api_route(path, handler, methods=[method])


if __name__ == "__main__":
    install()
    service.main()
