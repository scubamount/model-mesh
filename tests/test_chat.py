"""auto/chat and raw model ids, as a client sees them.

A fake provider stands in for the network. One table says what each model does.
"""

from __future__ import annotations

import json
import urllib.error

import pytest
from fastapi.testclient import TestClient

import model_mesh.app as A
from model_mesh.index import Index
from model_mesh.router import Router, RouterConfig

HELLO = {"role": "assistant", "content": "Hello from the last one."}


def _answer(message, **more):
    return 200, {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                 "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                 "usage": {"total_tokens": 3}, **more}


MODELS = {
    "v/busy-120b": (503, {"error": "overloaded"}),
    "v/retired-70b": (404, {"error": "no such model"}),
    "v/silent-31b": _answer({"role": "assistant", "content": ""}),
    "v/works-8b": _answer(HELLO),
}


class Provider:
    def __init__(self):
        self.models = dict(MODELS)
        self.bodies: list[dict] = []
        self.listed = 0

    def __call__(self, url, body, headers, timeout):
        self.bodies.append(body)
        return self.models[body["model"]]

    def catalog(self, base, key, timeout=30.0):
        self.listed += 1
        return set(self.models)

    @property
    def asked(self):
        return [b["model"] for b in self.bodies]


@pytest.fixture()
def provider(tmp_path, monkeypatch):
    """The app as a new install: an empty index and a provider with 4 models."""
    p = Provider()
    index = Index(tmp_path / "chat.db")
    monkeypatch.setattr(A, "INDEX", index)
    monkeypatch.setattr(A, "ROUTER", Router(index, "http://up/v1", "k", RouterConfig(),
                                            transport=p))
    monkeypatch.setattr(A, "fetch_catalog", p.catalog)
    return p


def _ask(model="auto/chat", **more):
    with TestClient(A.app) as client:
        return client.post("/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": "Say hello."}],
            **more})


def test_when_a_model_fails_the_next_one_answers(provider):
    """The first line of the README. Three models fail in three ways: too busy,
    retired, and an empty answer."""
    r = _ask()
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"] == HELLO
    assert r.headers["x-mesh-routed-model"] == "v/works-8b"
    assert r.headers["x-mesh-attempts"] == "4"
    assert provider.asked == list(MODELS)


def test_the_next_request_starts_with_the_model_that_answered(provider):
    _ask()
    provider.bodies.clear()
    assert _ask().status_code == 200
    assert provider.asked == ["v/works-8b"]


def test_when_every_model_fails_the_error_names_each_try(provider):
    provider.models = {m: (503, {"error": "overloaded"}) for m in MODELS}
    r = _ask()
    assert r.status_code == 503
    assert r.json()["error"]["message"] == (
        "every model failed for auto/chat. First v/busy-120b: http-503 overloaded")
    assert {t["model_id"] for t in r.json()["models_tried"]} == set(MODELS)
    assert {t["detail"] for t in r.json()["models_tried"]} == {"overloaded"}


def test_a_request_that_every_model_refuses_costs_no_model_its_place(provider):
    """A 400 for all of them is the caller's mistake. It must not keep the
    models out of the next chat."""
    provider.models = {m: (400, {"error": "temperature is too high"}) for m in MODELS}
    r = _ask(temperature=5)
    assert r.status_code == 400
    assert "temperature is too high" in r.json()["error"]["message"]
    assert provider.asked == list(MODELS), "each model is asked once, then it stops"

    provider.models = {m: _answer(HELLO) for m in MODELS}
    provider.bodies.clear()
    assert _ask().status_code == 200
    assert provider.asked == ["v/busy-120b"]


def test_a_model_that_refuses_the_test_question_is_left_out(provider):
    """Every test question is alike, so here a refusal does say something."""
    provider.models["v/busy-120b"] = (400, {"error": "can not chat"})
    A.INDEX.sync_catalog("nim", set(MODELS))
    from model_mesh.opclass import probe_messages
    A.ROUTER.probe_verdict("v/busy-120b", "chat", probe_messages("chat"))
    assert A.ROUTER.exclusion_reason("v/busy-120b", "chat") == "reject"


def test_a_wrong_key_is_named_and_a_right_one_works_at_once(provider):
    provider.models = {m: (401, {"error": "unauthorized"}) for m in MODELS}
    r = _ask()
    assert r.status_code == 503 and "check API key" in r.json()["error"]["message"]
    provider.models = {m: _answer(HELLO) for m in MODELS}
    assert _ask().status_code == 200


def test_the_first_request_reads_the_model_list_and_later_ones_do_not(provider):
    _ask()
    _ask()
    assert provider.listed == 1


def test_an_unreadable_model_list_is_named_in_the_error(provider, monkeypatch):
    def refused(*a, **k):
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(A, "fetch_catalog", refused)
    r = _ask()
    assert r.status_code == 503
    message = r.json()["error"]["message"]
    assert "model list" in message and "refused" in message


def test_an_alias_that_fits_no_model_says_so(provider, monkeypatch):
    monkeypatch.setitem(A.CFG["aliases"], "auto/mine", {"include": ["nothing-like-it"]})
    r = _ask("auto/mine")
    assert r.status_code == 503 and "auto/mine" in r.json()["error"]["message"]


def test_an_alias_of_your_own_is_a_chat_unless_it_says_otherwise(provider, monkeypatch):
    monkeypatch.setitem(A.CFG["aliases"], "auto/mine", {"include": ["*works*"]})
    assert _ask("auto/mine").status_code == 200


def test_an_alias_set_to_null_is_switched_off(tmp_path):
    from model_mesh.config import load_config
    path = tmp_path / "config.yaml"
    path.write_text("aliases:\n  auto/retain: null\n")
    aliases = load_config(path)["aliases"]
    assert "auto/retain" not in aliases and "auto/chat" in aliases


def test_a_raw_model_id_goes_to_that_model_only(provider):
    assert _ask("v/works-8b").json()["choices"][0]["message"] == HELLO
    r = _ask("v/busy-120b")
    assert r.status_code == 502 and r.json()["attempt"]["status"] == "http-503"
    assert provider.asked == ["v/works-8b", "v/busy-120b"]
    provider.models["v/works-8b"] = (422, {"error": "no such field"})
    assert _ask("v/works-8b").status_code == 400


def _events(r):
    assert r.headers["content-type"].startswith("text/event-stream")
    lines = [x[6:] for x in r.text.split("\n\n") if x]
    assert lines[-1] == "[DONE]"
    return [json.loads(x) for x in lines[:-1]]


@pytest.mark.parametrize("model", ["auto/chat", "v/works-8b"])
def test_a_streaming_client_gets_the_whole_answer_in_one_event(provider, model):
    first, last = _events(_ask(model, stream=True, stream_options={"include_usage": True}))
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"] == HELLO
    assert first["choices"][0]["finish_reason"] is None
    assert last["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert last["usage"] == {"total_tokens": 3}
    assert all("stream" not in b and "stream_options" not in b for b in provider.bodies)


def test_a_streamed_tool_call_carries_its_index(provider):
    call = {"id": "c1", "type": "function",
            "function": {"name": "look", "arguments": "{}"}}
    provider.models = {"v/works-8b": _answer(
        {"role": "assistant", "content": None, "tool_calls": [call]})}
    first, _ = _events(_ask(stream=True))
    assert first["choices"][0]["delta"] == {
        "role": "assistant", "tool_calls": [{"index": 0, **call}]}


@pytest.mark.parametrize("body", [
    b"{nope", b"[]", b'{"model": "auto/chat"}',
    b'{"model": "auto/chat", "messages": ["hi"]}',
])
def test_a_body_that_is_not_a_chat_is_a_400(provider, body):
    with TestClient(A.app) as client:
        assert client.post("/v1/chat/completions", content=body).status_code == 400
    assert provider.asked == []


@pytest.mark.parametrize("origin,status", [
    ("https://example.com", 403), ("http://localhost.example.com", 403), ("null", 403),
    ("http://localhost:3000", 200), ("http://127.0.0.1:8002", 200),
    ("app://chat", 200), (None, 200),
])
def test_a_web_page_can_not_spend_the_key(provider, origin, status):
    """A text/plain POST needs no permission from the server, so the browser
    sends it. The server has to refuse it."""
    headers = {"content-type": "text/plain", **({"origin": origin} if origin else {})}
    with TestClient(A.app) as client:
        r = client.post("/v1/chat/completions", headers=headers, content=json.dumps(
            {"model": "auto/chat", "messages": [{"role": "user", "content": "hi"}]}))
    assert r.status_code == status
    assert bool(provider.bodies) is (status == 200)
