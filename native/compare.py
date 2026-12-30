# SPDX-License-Identifier: Apache-2.0
"""Replay local HTTP traffic against Python, the extension and the standalone server."""

import argparse
import asyncio
import json
import os
import platform
import random
import re
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import AsyncExitStack, asynccontextmanager
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAT = "/v1/chat/completions"
REQUEST = {
    "model": "auto/chat",
    "messages": [{"role": "user", "content": "Say hello."}],
}
NATIVE = Path(
    os.environ.get("MESH_NATIVE_BIN", ROOT / "native/build/model-mesh")
).resolve()
ENGINES = {
    "python": [sys.executable, "-B", "-m", "model_mesh.app"],
    "blood": [sys.executable, "-B", "-m", "native.serve"],
    "native": [str(NATIVE)],
}
DEMO = ["demo/atlas-120b", "demo/birch-70b", "demo/cedar-31b", "demo/dune-8b"]


def encode(value):
    return json.dumps(value).encode()


async def read(reader):
    head = (await reader.readuntil(b"\r\n\r\n")).decode("latin1").split("\r\n")
    headers = [line.split(": ", 1) for line in head[1:] if line]
    size = next((int(v) for k, v in headers if k.lower() == "content-length"), 0)
    return head[0], headers, await reader.readexactly(size)


class Provider:
    port: int = 0

    def __init__(self):
        self.models = DEMO
        self.calls = []
        self.catalog = 200
        self.example = False

    async def serve(self, reader, writer):
        try:
            line, headers, raw = await read(reader)
            self.calls.append((line, headers, raw))
            extra = ""
            if line.startswith("GET "):
                status = self.catalog
                data = encode({"data": [{"id": m} for m in self.models]})
            else:
                req = json.loads(raw)
                model = req["model"]
                case = req.get("case", "ok")
                if self.example:
                    case = dict(zip(DEMO, [503, 404, "timeout", "ok"]))[model]
                if case == "sweep":
                    case = "ok" if model == DEMO[-1] else 503
                if case == "reprobe":
                    case = 503 if model == DEMO[0] else "ok"
                if case == "cut":
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabc"
                    )
                    return
                if case == "disconnect":
                    return
                if case == "timeout":
                    await asyncio.sleep(0.45)
                status = 200
                msg: dict[str, object] = {"role": "assistant", "content": "Hello."}
                if case == "tool":
                    msg.update(
                        content=None,
                        tool_calls=[{"id": "test", "function": {"name": "test"}}],
                    )
                if case == "big":
                    msg["content"] = "a" * 1048576
                if case == "empty":
                    msg["content"] = ""
                if case == "unicode":
                    msg["content"] = "café 中文"
                data = encode(
                    {
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {"index": 0, "message": msg, "finish_reason": "stop"}
                        ],
                        "usage": {"total_tokens": 3},
                    }
                )
                if isinstance(case, int):
                    status = case
                    data = encode({"error": "fixture-key: busy"})
                    if status == 429:
                        extra = "Retry-After: 0\r\n"
                if case == "garbage":
                    data = b"not JSON"
            writer.write(
                f"HTTP/1.1 {status} Reply\r\nContent-Type: application/json\r\n{extra}"
                f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode()
                + data
            )
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


@asynccontextmanager
async def provider():
    p = Provider()
    async with await asyncio.start_server(
        p.serve, "127.0.0.1", 0, backlog=256
    ) as server:
        p.port = server.sockets[0].getsockname()[1]
        yield p


async def request(port, body=REQUEST, path=CHAT, extra="", mode=""):
    async with asyncio.timeout(12):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            data = (
                body
                if isinstance(body, bytes)
                else encode(body)
                if body is not None
                else b""
            )
            method = "POST" if body is not None else "GET"
            writer.write(
                f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{extra}"
                f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
                "Connection: close\r\n\r\n".encode()
            )
            if mode == "cut":
                writer.write(data[:-1])
                await writer.drain()
                return
            if mode == "slow":
                writer.write(data[:8])
                await writer.drain()
                await asyncio.sleep(0.035)
                data = data[8:]
            writer.write(data)
            await writer.drain()
            if mode == "abandon":
                await reader.readuntil(b"\r\n\r\n")
                return
            if mode == "slow":
                await asyncio.sleep(0.08)
            return await read(reader)
        finally:
            writer.close()


@asynccontextmanager
async def mesh(engine, provider, options=None, *, fd_limit=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        config = {
            "listen": {"port": port},
            "provider": {
                "name": "demo",
                "api_key_env": "DEMO_KEY",
                "base_url": f"http://127.0.0.1:{provider.port}/v1",
            },
            **(options or {}),
        }
        (home / "config.yaml").write_bytes(encode(config))
        log = home / "log"
        env = {"HOME": tmp, "MESH_HOME": tmp, "NO_PROXY": "*"}
        (home / ".env").write_text("DEMO_KEY=fixture-key\n")
        command = ENGINES[engine]
        if fd_limit is not None:
            command = [
                "/bin/sh",
                "-c",
                'ulimit -n "$1" && shift && exec "$@"',
                "mesh",
                str(fd_limit),
                *command,
            ]
        with log.open("wb") as f:
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=f,
                stderr=f,
            )
        try:
            async with asyncio.timeout(10):
                while child.poll() is None:
                    try:
                        reply = await request(port, None, "/v1/models")
                        assert reply is not None
                        line, _, _ = reply
                    except ConnectionRefusedError:
                        await asyncio.sleep(0.02)
                    else:
                        assert " 200 " in line, line
                        break
                else:
                    raise RuntimeError(f"{engine} stopped: {log.read_text()[-2000:]}")
            yield port, child, home
            assert child.poll() is None, log.read_text()[-2000:]
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    await asyncio.to_thread(child.wait, 3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise


async def descriptor_recovery():
    async with provider() as p, mesh("native", p, fd_limit=24) as (port, child, home):
        clients = []
        log = home / "log"
        try:
            async with asyncio.timeout(4):
                for _ in range(60):
                    clients.append(await asyncio.open_connection("localhost", port))
                while "accept failed:" not in log.read_text():
                    assert child.poll() is None, f"listener exited: {child.returncode}"
                    await asyncio.sleep(0.02)
                await asyncio.sleep(0.25)
                text = log.read_text()
                assert text.count("accept failed:") == 1 and "retrying" in text, text
        finally:
            for _, writer in clients:
                writer.close()
        async with asyncio.timeout(4):
            line, _, _ = await request(port, None, "/v1/models")
            assert " 200 " in line, line
        print("descriptor limit 24: recovered after 60 idle connections")


def rss(child):
    return int(
        subprocess.check_output(["ps", "-o", "rss=", "-p", str(child.pid)], timeout=2)
    )


async def batch(p, port, width, *, first=False):
    p.calls.clear()
    body = REQUEST if port != p.port else {**REQUEST, "model": p.models[1]}
    start = time.perf_counter_ns()
    replies = await asyncio.gather(*(request(port, body) for _ in range(width)))
    elapsed = time.perf_counter_ns() - start
    assert len(p.calls) == width + int(first), len(p.calls)
    if first:
        assert p.calls[0][0].startswith("GET /v1/models ")
    for reply in replies:
        assert reply is not None
        line, headers, raw = reply
        assert (
            " 200 " in line
            and json.loads(raw)["choices"][0]["message"]["content"] == "Hello."
        )
        if port != p.port:
            assert dict(headers)["x-mesh-attempts"] == "1"
            assert dict(headers)["x-mesh-routed-model"] == p.models[1]
    return elapsed


async def times(engines, widths):
    async with provider() as p:
        p.models = ["demo/one-8b", "demo/two-70b"]
        rows = []
        for width in widths:
            async with AsyncExitStack() as stack:
                running = {}
                if width:
                    for e in engines:
                        running[e] = await stack.enter_async_context(mesh(e, p))
                        await batch(p, running[e][0], 1, first=True)
                order = ["direct", *engines]
                for i in range(8):
                    row = {
                        "width": width or "first",
                        "pair": i,
                        "load": os.getloadavg(),
                    }
                    for e in order[:: 1 if i % 2 else -1]:
                        if e == "direct":
                            row[e] = await batch(p, p.port, width or 1)
                        elif not width:
                            async with mesh(e, p) as (port, child, _):
                                row[e] = await batch(p, port, 1, first=True)
                                row[e + "_rss_kib"] = rss(child)
                        else:
                            row[e] = await batch(p, running[e][0], width)
                            row[e + "_rss_kib"] = rss(running[e][1])
                    if i:
                        rows.append(row)
                group = rows[-7:]
                print(
                    width or "first",
                    {
                        e: round(statistics.median(r[e] for r in group) / 1e6, 3)
                        for e in order
                    },
                    {
                        e: statistics.median(r[e + "_rss_kib"] for r in group)
                        for e in engines
                    },
                    flush=True,
                )
        print(
            json.dumps(
                {
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "units": "ns per batch, resident KiB after each batch",
                    "runs": rows,
                }
            )
        )


def normalized(reply):
    if reply is None:
        return None
    status, pairs, body = reply
    headers = {name.lower(): value for name, value in pairs}
    assert len(pairs) == len(headers) and int(headers["content-length"]) == len(body)
    assert parsedate_to_datetime(headers["date"]).tzinfo is not None
    assert b"fixture-key" not in body
    if b'"latency_ms":' in body:
        # A measured duration can have different numbers of digits.
        payload = json.loads(body)
        attempts = payload.get("models_tried") or [payload["attempt"]]
        for attempt in attempts:
            value = attempt["latency_ms"]
            assert value is None or value >= 0
        body = re.sub(rb'"latency_ms":[0-9.+e-]+', b'"latency_ms":0', body)
        headers["content-length"] = str(len(body))
    headers["date"] = "<date>"
    # Server identity is implementation-specific. Compare all application headers.
    if "server" in headers:
        assert headers.pop("server") == "uvicorn"
    return status, headers, body


def upstream(call):
    line, pairs, raw = call
    headers = {k.lower(): v for k, v in pairs}
    assert len(headers) == len(pairs)
    if raw:
        assert int(headers["content-length"]) == len(raw)
    if "user-agent" in headers:
        assert headers.pop("user-agent").startswith("Python-urllib/")
    return line, headers, raw


def evidence(home, *, concurrent=False):
    with sqlite3.connect(home / "mesh.db") as db:
        samples = db.execute(
            "select id, model_id, op_class, source, status, payload_chars, "
            "ts > 0, latency_ms >= 0, request_id "
            "from samples order by rowid"
        ).fetchall()
        groups = {}
        samples = [
            (*row[:-1], groups.setdefault(row[-1], len(groups)) if row[-1] else None)
            for row in samples
        ]
        breaker = db.execute(
            "select model_id, state, consec_fails, cooldown_s, updated_at > 0, "
            "cooldown_until > 0 from breaker order by model_id"
        ).fetchall()
        models = db.execute(
            "select id, provider, first_seen > 0, last_seen >= first_seen, "
            "eol_at > 0, eol_reason from models order by id"
        ).fetchall()
    audit = home / "audit" / "exclusions.jsonl"
    rows = []
    if audit.is_file():
        for line in audit.read_text().splitlines():
            record = json.loads(line)
            assert record.pop("ts") > 0
            assert record.pop("elapsed_ms") >= 0
            rid = record["request_id"]
            assert re.fullmatch("[0-9a-f]{32}", rid)
            record["request_id"] = groups.setdefault(rid, len(groups))
            rows.append(record)
    assert len({r["request_id"] for r in rows}) == len(rows)
    assert {r[-1] for r in samples if r[-1] is not None} <= {
        r["request_id"] for r in rows
    }
    if concurrent:
        # Identical simultaneous requests can finish writing the audit in any order.
        rows.sort(key=lambda row: row["request_id"])
        assert len(rows) == len(samples) == 129
    log = (home / "log").read_text()
    assert "fixture-key" not in log, log
    messages = [
        re.sub(r"\bms=\d+", "ms=<clock>", line)
        for line in log.splitlines()
        if line.startswith(
            (
                "transient ",
                "reject ",
                "fidelity-fail ",
                "breaker-",
                "quota-",
                "local-fault ",
                "provider-pause ",
            )
        )
    ]
    return samples, breaker, models, rows, messages


def cases():
    rng = random.Random(1741)
    yield ({}, "")
    yield (b'{"messages":[null]}', "")
    yield (b'{"model":', "")
    yield (b"\xff", "")
    yield ([], "")
    yield (REQUEST, "cut")
    yield ({**REQUEST, "stream": True, "case": "big"}, "slow")
    yield ({**REQUEST, "case": "big"}, "abandon")
    for case in (
        "empty",
        "tool",
        "cut",
        "disconnect",
        "garbage",
        "timeout",
        400,
        401,
        403,
        404,
        410,
        413,
        422,
        429,
        503,
    ):
        yield ({**REQUEST, "model": f"raw/{case}", "case": case, "stream": True}, "")
    for i in range(80):
        content = rng.choice(["a", "中文", None, [{"type": "text", "text": "a"}]])
        yield (
            {
                "model": rng.choice([f"raw/{i}", "auto/chat", "auto/reflect"]),
                "messages": [{"role": "user", "content": content}],
                "stream": rng.choice([True, False, None, 1]),
                "stream_options": {"include_usage": True},
                "case": rng.choice(["ok", "unicode", "tool", 400, 413, 422]),
            },
            "",
        )


def seed_evidence(home, aliases):
    from model_mesh.index import Index

    rng = random.Random(729)
    index = Index(home / "mesh.db")
    names = ["xxl", "v-7b", "v-7.5b", "v-18b", "v-45b", "v-100b", "tiny", "x-550b-a55b"]
    for alias in aliases:
        for suffix in names:
            model = f"{alias}/{suffix}"
            index.ensure_model(model, "demo")
            for _ in range(rng.randrange(24)):
                status = rng.choice(["ok", "ok", "http-503", "fidelity-fail"])
                latency = rng.choice([10, 100, 9000, 20000, 78000])
                index.record(model, "chat", "request", status, latency)
    index._conn.close()


async def replay(p, engine, options, traffic):
    p.calls.clear()
    p.catalog = 200
    p.example = False
    results = []
    async with mesh(engine, p, options) as (port, _, home):
        if "aliases" in options:
            seed_evidence(home, options["aliases"])
        for body, mode in traffic:
            p.example = mode == "example"
            p.catalog = 503 if mode == "catalog-error" else 200
            path = "/health" if body is None else CHAT
            extra = "Origin: https://example.org\r\n" if mode == "origin" else ""
            before = len(p.calls)
            if mode == "rotate":
                (home / ".env").write_text("DEMO_KEY=changed-fixture\n")
            if mode == "concurrent":
                replies = await asyncio.gather(
                    *(request(port, body) for _ in range(128))
                )
                assert len(p.calls) == before + 128
                assert all(" 200 " in reply[0] for reply in replies)
                results.extend(map(normalized, replies))
                continue
            if mode == "recovered":
                await asyncio.sleep(0.3)
            reply = await request(port, body, path, extra, mode)
            if mode == "drained":
                assert " 503 " in reply[0] and b"skipped-budget" in reply[2], reply
                assert (
                    sum(line.startswith("POST ") for line, _, _ in p.calls[before:])
                    == 1
                )
            if mode == "resting":
                assert " 503 " in reply[0] and len(p.calls) == before
            if mode == "recovered":
                assert " 200 " in reply[0] and len(p.calls) == before + 1
            if mode == "rotate":
                assert len(p.calls) > before
                for _, pairs, _ in p.calls[before:]:
                    assert dict(pairs)["Authorization"] == "Bearer changed-fixture"
            if mode == "cut":
                assert len(p.calls) == before
            if mode == "abandon":
                assert len(p.calls) == before + 1
            results.append(normalized(reply))
        transcript = [upstream(call) for call in p.calls]
        assert all(b'"stream_options"' not in raw for _, _, raw in transcript)
        concurrent = any(mode == "concurrent" for _, mode in traffic)
        return results, transcript, evidence(home, concurrent=concurrent)


async def compare(engines):
    async with provider() as p:
        # Record the actual request made by the public example, not a retyped fixture.
        sys.path.insert(0, str(ROOT))
        from examples.failover import ask

        await asyncio.to_thread(ask, f"http://127.0.0.1:{p.port}")
        recorded = p.calls.pop()[2]
        count = calls = 0
        scripts = [
            (
                {"request_timeout_s": 0.2},
                [
                    (None, ""),
                    (recorded, "catalog-error"),
                    (recorded, "origin"),
                    (recorded, "example"),
                    (recorded, "example"),
                    (None, ""),
                    (None, "catalog-error"),
                    *cases(),
                ],
            ),
            (
                {"max_attempts": 1, "reprobe_top_n": 1},
                [
                    ({**REQUEST, "case": "reprobe"}, ""),
                    ({**REQUEST, "case": "sweep"}, ""),
                    ({**REQUEST, "case": 503}, ""),
                    (None, ""),
                ],
            ),
            (
                {},
                [
                    ({**REQUEST, "case": 401}, ""),
                    (None, ""),
                    ({**REQUEST, "case": 429}, ""),
                    (None, ""),
                ],
            ),
            ({"total_budget_s": 0.5}, [(REQUEST, ""), (None, "")]),
            ({"total_budget_s": 0}, [(REQUEST, ""), (None, "")]),
            (
                {
                    "total_budget_s": 1.2,
                    "min_useful_dial_s": 0.1,
                    "request_timeout_s": 0.35,
                    "reprobe_top_n": 0,
                },
                [({**REQUEST, "case": "timeout"}, "drained")],
            ),
            (
                {"breaker_threshold": 1, "breaker_cooldown_s": 0.2, "reprobe_top_n": 0},
                [
                    ({**REQUEST, "case": 503}, ""),
                    (REQUEST, "resting"),
                    (REQUEST, "recovered"),
                ],
            ),
            ({}, [(REQUEST, ""), (REQUEST, "concurrent")]),
            ({}, [({**REQUEST, "case": 401}, ""), (REQUEST, "rotate"), (None, "")]),
        ]
        aliases = {
            f"seed-{i:02}": {"include": [f"SEED-{i:02}/*"], "exclude": ["tiny"]}
            for i in range(16)
        }
        runs: list[tuple[dict[str, object], list[tuple[object, str]]]] = [
            ({"router": router}, list(traffic)) for router, traffic in scripts
        ]
        runs.append(
            (
                {"aliases": aliases, "router": {"tier_overrides": {"seed-01/v-7b": 5}}},
                [({**REQUEST, "model": alias}, "") for alias in aliases],
            )
        )
        for options, traffic in runs:
            old = await replay(p, "python", options, traffic)
            for engine in engines:
                new = await replay(p, engine, options, traffic)
                for kind, a, b in zip(
                    (
                        "reply",
                        "provider",
                        "samples",
                        "breaker",
                        "models",
                        "audit",
                        "messages",
                    ),
                    (*old[:2], *old[2]),
                    (*new[:2], *new[2]),
                ):
                    assert len(a) == len(b), (engine, kind, len(a), len(b))
                    for i, (x, y) in enumerate(zip(a, b)):
                        assert x == y, (engine, kind, i, str(x)[:1000], str(y)[:1000])
            count += len(old[0])
            calls += len(old[1])
        print(
            f"{count} requests including 80 seeded bodies and 16 seeded pools, "
            f"{calls} provider calls per engine: equal"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--times", action="store_true")
    parser.add_argument("--engine", choices=("blood", "native"), action="append")
    parser.add_argument(
        "--width",
        type=int,
        choices=[0, 1, 16, 128],
        help="0: first chat, including catalog",
    )
    args = parser.parse_args()
    if args.times or args.baseline:
        widths = [args.width] if args.width is not None else [0, 1, 16, 128]
        asyncio.run(times(["python"] if args.baseline else list(ENGINES), widths))
    else:
        engines = args.engine or ["blood", "native"]
        if "native" in engines:
            asyncio.run(descriptor_recovery())
        asyncio.run(compare(engines))
