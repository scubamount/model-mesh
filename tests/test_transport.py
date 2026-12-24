"""The real HTTP client of the router, against a real server on this computer.

The other tests replace it. These are the things only a socket shows.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from model_mesh.index import Index
from model_mesh.router import Router, RouterConfig

ANSWER = {"choices": [{"message": {"content": "hello"}}]}


class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        if model.startswith("v/drips-"):
            # A queue that keeps the line open with blank lines, for 3 seconds.
            self.send_response(int(model.removeprefix("v/drips-")))
            self.end_headers()
            try:
                for _ in range(60):
                    self.wfile.write(b"\n")
                    time.sleep(0.05)
            except OSError:
                pass                      # the client has gone, as it should
        elif model == "v/breaks-120b":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b'10\r\n{"choices": [{"m\r\n')
        elif model == "v/garbles-120b":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"\x1f\x8b\xff not text")
        elif model == "v/lists-70b":
            self._reply(503, [{"error": {"message": "overloaded"}}])
        elif model == "v/throttled-31b":
            self._reply(429, {"error": "slow down"}, {"Retry-After": "7"})
        else:
            self._reply(200, ANSWER)

    def _reply(self, code, body, headers=None):
        data = json.dumps(body).encode()
        self.send_response(code)
        for k, v in {**(headers or {}), "Content-Length": str(len(data))}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def base():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def _router(tmp_path, base, **cfg):
    return Router(Index(tmp_path / "t.db"), base, "k", RouterConfig(**cfg))


def _post(router, base, model, timeout=5.0):
    return router._http_post(base + "/chat/completions", {"model": model}, {}, timeout)


@pytest.mark.parametrize("model,status", [("v/drips-200", 598), ("v/drips-503", 503)])
def test_the_time_limit_holds_while_the_provider_sends_blank_lines(
        tmp_path, base, model, status):
    start = time.monotonic()
    assert _post(_router(tmp_path, base), base, model, timeout=0.3)[0] == status
    assert time.monotonic() - start < 1.5


@pytest.mark.parametrize("model,status,reason", [
    ("v/lists-70b", "http-503", "overloaded"),        # the error is a list
    ("v/breaks-120b", "http-598", "IncompleteRead"),  # the line goes dead halfway
    ("v/garbles-120b", "http-599", "malformed"),      # the answer is not text
])
def test_an_odd_failure_moves_on_to_the_next_model(tmp_path, base, model, status, reason):
    router = _router(tmp_path, base)
    result = router.route([model, "v/works-8b"], {"messages": []}, "chat")
    assert result.ok and result.model_id == "v/works-8b"
    assert result.attempts[0].status == status and reason in result.attempts[0].detail


def test_retry_after_is_read_from_the_header(tmp_path, base):
    status, body = _post(_router(tmp_path, base), base, "v/throttled-31b")
    assert status == 429 and body["_retry_after_s"] == 7.0


def test_nobody_there_is_a_failure_of_the_provider(tmp_path):
    status, body = _post(_router(tmp_path, "x"), "http://127.0.0.1:9/v1", "m")
    assert status == 598 and "refused" in body["error"].lower()
