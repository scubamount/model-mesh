"""The real HTTP client of the router, against a real server on this computer.

The other tests replace it. These are the things only a socket shows.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from model_mesh.discovery import fetch_catalog
from model_mesh.index import Index
from model_mesh.router import Router, RouterConfig

ANSWER = {"choices": [{"message": {"content": "hello"}}]}
SECRET = "canary-key-0123456789"


def _says(**message):
    return json.dumps({"choices": [{"message": message}]})


# Bodies in a form that no client expects, with the status that they come with.
ODD = {
    "message-null": (200, '{"choices": [{"message": null}]}'),
    "message-text": (200, '{"choices": [{"message": "hello"}]}'),
    "message-list": (200, '{"choices": [{"message": []}]}'),
    "content-parts": (200, _says(content=[{"type": "text", "text": "hello"}])),
    "content-number": (200, _says(content=7)),
    "content-object": (200, _says(content={"a": 1})),
    "call-null": (200, _says(content=None, tool_calls=[None])),
    "call-empty": (200, _says(content=None, tool_calls=[{}])),
    "text-and-call-null": (200, _says(content="hello", tool_calls=[None])),
    "calls-object": (200, _says(content="hello", tool_calls={"a": 1})),
    "second-choice-null": (200, '{"choices": [{"message": {"content": "hello"}}, null]}'),
    "nan": (200, '{"choices": [{"message": {"content": "hello"}}], "usage": NaN}'),
    "infinite": (200, '{"choices": [{"message": {"content": "hello"}}], "usage": 1e999}'),
    "half-a-letter": (200, '{"choices": [{"message": {"content": "hello \\ud83d"}}]}'),
    "json-null": (200, "null"),
    "accepted-null": (202, "null"),
    "accepted-list": (202, "[]"),
    "error-half-a-letter": (503, '{"error": "busy \\ud83d"}'),
    "error-nested": (503, '{"error": ' + "[" * 100_000 + "]" * 100_000 + "}"),
}


class Provider(BaseHTTPRequestHandler):
    elsewhere: list[str] = []          # what arrived at the address of a redirect

    def do_GET(self):
        if self.path.startswith("/moved-"):
            self._move(int(self.path[7:10]))
        elif self.path.startswith("/quotes/"):
            self.send_error(401, "bad key " + self.headers["Authorization"])
        else:
            self.elsewhere.append(self.path)
            self._reply(200, {"data": []})

    def _move(self, code):
        self._reply(code, {}, {
            "Location": f"http://localhost:{self.server.server_port}/elsewhere"})

    def do_POST(self):
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        if model.startswith("v/odd-"):
            code, text = ODD[model.removeprefix("v/odd-")]
            self._reply(code, text.encode())
        elif model.startswith("v/drips-"):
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
        elif model == "v/short-120b":
            data = json.dumps(ANSWER).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data) + 1))
            self.end_headers()
            self.wfile.write(data)
        elif model == "v/late-120b":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            time.sleep(0.7)
            self.wfile.write(b"{")
            time.sleep(1)
        elif model == "v/garbles-120b":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"\x1f\x8b\xff not text")
        elif model == "v/lists-70b":
            self._reply(503, [{"error": {"message": "overloaded"}}])
        elif model.startswith("v/moves-"):
            self._move(int(model.removeprefix("v/moves-")))
        elif model.startswith("v/quotes-"):
            text = "x" * 180 + self.headers["Authorization"]
            self._reply(int(model.removeprefix("v/quotes-")),
                        {"error": text, "choices": [{"message": {"content": text}}]})
        elif model.startswith("v/waits-"):
            self._reply(429, {"error": "slow down"},
                        {"Retry-After": model.removeprefix("v/waits-")})
        elif model == "v/throttled-31b":
            self._reply(429, {"error": "slow down"}, {"Retry-After": "7"})
        else:
            self._reply(200, ANSWER)

    def _reply(self, code, body, headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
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


def test_a_late_first_byte_does_not_restart_the_timeout(tmp_path, base):
    router = _router(tmp_path, base, request_timeout_s=1)
    start = time.monotonic()
    result = router.route(["v/late-120b", "v/works-8b"], {"messages": []}, "chat")
    assert result.ok and result.model_id == "v/works-8b"
    assert result.attempts[0].status == "http-598"
    assert time.monotonic() - start < 1.4


@pytest.mark.parametrize("model,status,reason", [
    ("v/lists-70b", "http-503", "overloaded"),        # the error is a list
    ("v/breaks-120b", "http-598", "IncompleteRead"),  # the line goes dead halfway
    ("v/short-120b", "http-598", "IncompleteRead"),   # valid JSON but the transfer ended early
    ("v/garbles-120b", "http-599", "malformed"),      # the answer is not text
])
def test_an_odd_failure_moves_on_to_the_next_model(tmp_path, base, model, status, reason):
    router = _router(tmp_path, base)
    result = router.route([model, "v/works-8b"], {"messages": []}, "chat")
    assert result.ok and result.model_id == "v/works-8b"
    assert result.attempts[0].status == status and reason in result.attempts[0].detail


@pytest.mark.parametrize("form", ODD)
def test_an_answer_in_an_odd_form_counts_as_failed(tmp_path, base, form):
    """If it ended the request instead, nothing would be recorded, and every later
    request would start with this model again."""
    models = [f"v/odd-{form}", "v/works-8b"]
    router = _router(tmp_path, base)
    router.index.sync_catalog("nim", set(models))
    result = router.route(models, {"messages": []}, "chat")
    assert result.ok and [a.model_id for a in result.attempts] == models
    json.dumps(vars(result.attempts[0]), ensure_ascii=False).encode()    # it can be shown
    assert router.probe_verdict(models[0], "chat", [])[0] != "pass"
    after_a_restart = _router(tmp_path, base)                            # the same file
    assert after_a_restart.index.score(models[0], "chat").success_rate == 0.0
    assert after_a_restart.route(models, {"messages": []}, "chat").model_id == "v/works-8b"


def test_retry_after_is_read_from_the_header(tmp_path, base):
    status, body = _post(_router(tmp_path, base), base, "v/throttled-31b")
    assert status == 429 and body["_retry_after_s"] == 7.0


def test_retry_after_can_be_a_date(tmp_path, base):
    date = formatdate(time.time() + 8, usegmt=True)
    _, body = _post(_router(tmp_path, base), base, f"v/waits-{date}")
    assert 6.0 < body["_retry_after_s"] <= 8.0


@pytest.mark.parametrize("value", [
    "soon", "1e999", "nan", "Wed, 99 Foo 2026", "7 Dec 10:11 Wed +99999999999999999999"])
def test_retry_after_that_is_neither_counts_as_missing(tmp_path, base, value):
    _, body = _post(_router(tmp_path, base), base, f"v/waits-{value}")
    assert body.get("_retry_after_s") is None


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_no_redirect_takes_the_key_along(tmp_path, base, code):
    Provider.elsewhere.clear()
    assert _post(_router(tmp_path, base), base, f"v/moves-{code}")[0] == code
    with pytest.raises(urllib.error.HTTPError):
        fetch_catalog(base.replace("/v1", f"/moved-{code}"), SECRET)
    assert Provider.elsewhere == []


@pytest.mark.parametrize("code", [200, 400, 401, 403, 422, 500, 503])
def test_a_key_that_the_provider_repeats_is_not_shown(tmp_path, base, code, caplog):
    """It stands at the place where the error text is cut, so a part of it would show.
    The 200 is no JSON, so it is logged as a wrong answer."""
    router = Router(Index(tmp_path / "t.db"), base, SECRET, RouterConfig())
    _, attempt = router.dial(f"v/quotes-{code}", {"messages": []}, "retain", "request")
    assert attempt.status != "ok" and SECRET[:6] not in attempt.detail + caplog.text


def test_a_key_in_the_messages_is_not_logged_on_a_bad_reply(tmp_path, base, caplog):
    router = Router(Index(tmp_path / "t.db"), base, SECRET, RouterConfig())
    messages = [{"role": "system", "content": SECRET}, {"role": "user", "content": SECRET}]
    _, attempt = router.dial("v/odd-message-null", {"messages": messages}, "chat", "request")
    assert attempt.status == "fidelity-fail"
    assert SECRET not in caplog.text


def test_a_key_in_the_status_line_of_the_list_is_not_shown(base):
    with pytest.raises(urllib.error.HTTPError) as error:
        fetch_catalog(base.replace("/v1", "/quotes"), SECRET)
    assert "401" in str(error.value) and SECRET not in str(error.value)


def test_nobody_there_is_a_failure_of_the_provider(tmp_path):
    status, body = _post(_router(tmp_path, "x"), "http://127.0.0.1:9/v1", "m")
    assert status == 598 and "refused" in body["error"].lower()
