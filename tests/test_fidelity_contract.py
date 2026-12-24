"""What counts as an answer in each lane, when the request has no schema."""

import json

import pytest

from model_mesh.opclass import (
    CONSOLIDATION_MESSAGES,
    RETAIN_MESSAGES,
    check_fidelity,
)


def resp(content):
    return {"choices": [{"message": {"content": content}}]}


# --- consolidation: creates, updates, deletes

def test_consolidation_empty_envelope_is_success():
    """Nothing had to change. That is a right answer."""
    ok, why = check_fidelity(
        resp('{"creates": [], "updates": [], "deletes": []}'), "consolidation")
    assert ok, why


def test_consolidation_populated_envelope_is_success():
    body = json.dumps({
        "creates": [{"text": "The user runs model-mesh locally.",
                     "source_fact_ids": ["fact-1"]}],
        "updates": [], "deletes": [],
    })
    ok, why = check_fidelity(resp(body), "consolidation")
    assert ok, why


def test_consolidation_partial_envelope_is_success():
    """Models leave out a key when they have nothing for it."""
    ok, why = check_fidelity(resp('{"creates": []}'), "consolidation")
    assert ok, why


def test_consolidation_rejects_missing_envelope():
    ok, why = check_fidelity(resp('{"facts": ["x"]}'), "consolidation")
    assert not ok
    assert "envelope" in why


def test_consolidation_rejects_non_list_member():
    ok, why = check_fidelity(
        resp('{"creates": "not-a-list", "updates": []}'), "consolidation")
    assert not ok
    assert "not a list" in why


def test_consolidation_rejects_prose():
    ok, why = check_fidelity(resp("Sure! Here are the observations:"),
                             "consolidation")
    assert not ok
    assert "not valid JSON" in why


def test_consolidation_rejects_empty_content():
    """Some models only think: their text is in `reasoning_content`, and `content` is empty."""
    ok, why = check_fidelity(resp(""), "consolidation")
    assert not ok
    assert "empty content" in why


def test_consolidation_rejects_json_array():
    ok, why = check_fidelity(resp('[{"text": "x"}]'), "consolidation")
    assert not ok
    assert "not an object" in why


def test_consolidation_accepts_fenced_envelope():
    ok, why = check_fidelity(
        resp('```json\n{"creates": [], "updates": [], "deletes": []}\n```'),
        "consolidation")
    assert ok, why


# --- the test question asks for what the check accepts

def test_probe_prompt_requests_the_real_contract():
    """The test question asks for the same form as the real requests."""
    sys_msg = CONSOLIDATION_MESSAGES[0]["content"]
    assert "creates" in sys_msg and "updates" in sys_msg and "deletes" in sys_msg
    assert "observation_id" not in sys_msg


def test_probe_prompt_example_passes_its_own_checker():
    ok, why = check_fidelity(
        resp('{"creates": [], "updates": [], "deletes": []}'), "consolidation")
    assert ok, why


# --- retain: a list of facts

@pytest.mark.parametrize("op_class", ["retain"])
def test_facts_contract_still_applies_to_other_op_classes(op_class):
    ok, why = check_fidelity(resp('{"facts": ["a"]}'), op_class)
    assert ok, why
    ok, why = check_fidelity(resp('{"facts": []}'), op_class)
    assert not ok
    assert "facts" in why


def test_retain_accepts_bare_array():
    ok, why = check_fidelity(resp('["a", "b"]'), "retain")
    assert ok, why


def test_retain_rejects_consolidation_envelope():
    """That form belongs to the other lane."""
    ok, why = check_fidelity(resp('{"creates": [], "updates": []}'), "retain")
    assert not ok


# --- reflect: plain text

def test_reflect_accepts_prose():
    ok, why = check_fidelity(
        resp("The library opens at nine and its reading room is upstairs."),
        "reflect")
    assert ok, why


def test_reflect_accepts_markdown():
    ok, why = check_fidelity(
        resp("## The library\n\n- opens: nine\n- reading room: upstairs\n"),
        "reflect")
    assert ok, why


def test_reflect_still_rejects_empty_content():
    ok, why = check_fidelity(resp(""), "reflect")
    assert not ok
    assert "empty content" in why


def test_reflect_alias_has_its_own_op_class():
    """Its answers have another form than those of retain, so its evidence is separate too."""
    from model_mesh.config import DEFAULTS
    assert DEFAULTS["aliases"]["auto/reflect"]["op_class"] == "reflect"


def test_reflect_probe_prompt_exists_and_passes_its_own_checker():
    """Without a test question of its own, the lane would get that of another one."""
    from model_mesh.opclass import PROMPTS, probe_messages
    assert "reflect" in PROMPTS
    msgs = probe_messages("reflect")
    assert msgs[0] != RETAIN_MESSAGES[0]
    sys_msg = msgs[0]["content"]
    assert "JSON" not in sys_msg or "No JSON required" in sys_msg
    ok, why = check_fidelity(resp("A grounded prose answer."), "reflect")
    assert ok, why


# --- a tool call is an answer

def _tool_call_resp(content=None):
    return {"choices": [{"message": {
        "content": content,
        "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": "recall",
                                     "arguments": '{"query": "projects"}'}}],
    }}]}


@pytest.mark.parametrize("op_class", ["reflect", "retain", "consolidation",
                                      "evolve"])
def test_tool_call_with_null_content_is_success(op_class):
    """In every lane: the request decides whether there are tools."""
    ok, why = check_fidelity(_tool_call_resp(None), op_class)
    assert ok, why


def test_empty_string_content_with_tool_calls_is_success():
    """Some providers write null, others an empty text."""
    ok, why = check_fidelity(_tool_call_resp(""), "reflect")
    assert ok, why


def test_no_content_and_no_tool_calls_is_still_a_failure():
    ok, why = check_fidelity(resp(""), "reflect")
    assert not ok
    assert "empty content" in why


def test_empty_tool_calls_list_is_not_a_tool_call():
    r = {"choices": [{"message": {"content": None, "tool_calls": []}}]}
    ok, why = check_fidelity(r, "reflect")
    assert not ok
    assert "empty content" in why
