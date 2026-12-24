"""The JSON schema of the request decides what counts as an answer.

The rule of the lane holds only without one.
"""

import json

from model_mesh.index import Index
from model_mesh.opclass import caller_schema, check_fidelity
from model_mesh.router import Router, RouterConfig

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["same", "other"]},
                   "note": {"type": "string"}},
    "required": ["verdict", "note"],
}
FACTS_SCHEMA = {"type": "object", "properties": {"facts": {"type": "array"}},
                "required": ["facts"]}


def body(schema, name="resp"):
    return {"messages": [{"role": "user", "content": "x"}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": name, "schema": schema,
                                                "strict": False}}}


def resp(content):
    return {"choices": [{"message": {"content": content}}]}


# --- the answer fits the schema

def test_dedup_merge_verdict_passes_on_consolidation():
    content = '{"verdict": "same", "note": "both name the table next to the window"}'
    assert check_fidelity(resp(content), "consolidation", body(VERDICT_SCHEMA)) == (True, "ok")


def test_dedup_keep_verdict_passes_on_consolidation():
    content = '{"verdict":"other","note":""}'
    assert check_fidelity(resp(content), "consolidation", body(VERDICT_SCHEMA)) == (True, "ok")


def test_retain_empty_facts_passes_when_schema_allows_it():
    assert check_fidelity(resp('{ "facts": [] }'), "retain", body(FACTS_SCHEMA)) == (True, "ok")


# --- the answer does not fit

def test_schema_rejects_missing_required_key():
    ok, why = check_fidelity(resp('{"verdict": "same"}'), "consolidation", body(VERDICT_SCHEMA))
    assert not ok and "missing required" in why


def test_schema_rejects_enum_violation():
    c = '{"verdict": "maybe", "note": ""}'
    ok, why = check_fidelity(resp(c), "consolidation", body(VERDICT_SCHEMA))
    assert not ok and "enum" in why


def test_schema_rejects_wrong_property_type():
    ok, why = check_fidelity(resp('{"facts": "none"}'), "retain", body(FACTS_SCHEMA))
    assert not ok and "facts" in why


def test_schema_rejects_wrong_top_level_type():
    ok, why = check_fidelity(resp('["a"]'), "retain", body(FACTS_SCHEMA))
    assert not ok and "top-level" in why


def test_schema_path_still_rejects_prose_and_empty():
    assert not check_fidelity(resp("Sure! Here you go"), "consolidation", body(VERDICT_SCHEMA))[0]
    assert not check_fidelity(resp(""), "consolidation", body(VERDICT_SCHEMA))[0]


def test_bool_is_not_a_json_number():
    s = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    assert not check_fidelity(resp('{"n": true}'), "retain", body(s))[0]
    assert check_fidelity(resp('{"n": 3}'), "retain", body(s))[0]


# --- without a schema

def test_no_schema_keeps_envelope_heuristic():
    ok, why = check_fidelity(resp('{"verdict": "same", "note": ""}'), "consolidation")
    assert not ok and "envelope" in why


def test_no_schema_keeps_nonempty_facts_rule():
    assert not check_fidelity(resp('{"facts": []}'), "retain")[0]


def test_json_object_mode_is_not_a_schema():
    b = {"response_format": {"type": "json_object"}}
    assert caller_schema(b) is None
    assert not check_fidelity(resp('{"facts": []}'), "retain", b)[0]


def test_malformed_response_format_is_ignored():
    for rf in (None, "json", {"type": "json_schema"}, {"type": "json_schema", "json_schema": "x"}):
        assert caller_schema({"response_format": rf}) is None


# --- the router passes the request to the check

def test_router_records_dedup_answer_as_ok(tmp_path):
    index = Index(tmp_path / "mesh.db")
    dedup = json.dumps({"verdict": "same", "note": "n"})

    def transport(url, b, headers, timeout):
        return 200, {"choices": [{"message": {"content": dedup}}], "model": b["model"]}

    r = Router(index, "http://up.example/v1", "k", RouterConfig(), transport=transport)
    index.sync_catalog("nim", {"m/a"})
    payload, att = r.dial("m/a", body(VERDICT_SCHEMA), "consolidation", source="request")
    assert payload is not None
    assert att.status == "ok", att


# --- evolve is plain text

def test_evolve_accepts_dspy_chatadapter_sections():
    c = "[[ ## reasoning ## ]]\nThe skill requires...\n\n[[ ## completed ## ]]"
    assert check_fidelity(resp(c), "evolve") == (True, "ok")


def test_evolve_accepts_smoke_check_ok():
    assert check_fidelity(resp("ok"), "evolve") == (True, "ok")


def test_evolve_still_rejects_empty_content():
    assert not check_fidelity(resp(None), "evolve")[0]


def test_evolve_with_schema_is_judged_by_schema():
    assert not check_fidelity(resp("plain prose"), "evolve", body(FACTS_SCHEMA))[0]
    assert check_fidelity(resp('{"facts": []}'), "evolve", body(FACTS_SCHEMA))[0]
