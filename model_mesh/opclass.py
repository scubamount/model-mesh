"""The lanes: one for each kind of work.

A lane (`op_class`) has a test question and a rule for what counts as an answer.
The test question must look like the real work, in its form and its length. A short
one only measures how long the queue is.
"""

from __future__ import annotations

import json
from typing import Optional

RETAIN_MESSAGES = [
    {
        "role": "system",
        "content": (
            "Extract atomic facts from the user text. Respond with ONLY a JSON "
            'object of the form {"facts": ["fact1", "fact2"]}. No prose, no markdown.'
        ),
    },
    {"role": "user", "content": "The library opens at nine and its reading room is upstairs."},
]

# The same form as the real requests. Otherwise a model could pass here and fail there.
CONSOLIDATION_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a memory consolidation system. Synthesize the new facts "
            "into observations, merging with existing observations when "
            "appropriate. Respond with ONLY a JSON object of the form "
            '{"creates": [], "updates": [], "deletes": []}. '
            "An empty envelope is valid when there is nothing to merge. "
            "No prose, no markdown."
        ),
    },
    {
        "role": "user",
        "content": json.dumps(
            {"facts": [{"text": "The user moved the meeting to Tuesday.",
                        "context": "conversation between agent and user"}],
             "observations": []}
        ),
    },
]

REFLECT_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You answer questions from the supplied memories. Reply in plain "
            "prose, grounded in what you were given. No JSON required."
        ),
    },
    {
        "role": "user",
        "content": (
            "Memories: the library opens at nine; its reading room is upstairs; "
            "the user works in the mornings.\n"
            "Question: when and where can the user read?"
        ),
    },
]

EVOLVE_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You follow the provided skill instructions to complete a task. "
            "Respond with ONLY a JSON object of the form "
            '{"facts": ["step1", "step2"]} listing the steps you would take. '
            "No prose, no markdown."
        ),
    },
    {
        "role": "user",
        "content": (
            "Skill: check that a server works before you send it requests.\n"
            "Task: the server has just started again. What do you do?"
        ),
    },
]

CHAT_MESSAGES = [
    {"role": "user", "content": "Reply with one short sentence: are you ready?"},
]

PROMPTS = {"chat": CHAT_MESSAGES,
           "retain": RETAIN_MESSAGES, "consolidation": CONSOLIDATION_MESSAGES,
           "reflect": REFLECT_MESSAGES, "evolve": EVOLVE_MESSAGES}

# The lane of an alias that names none.
DEFAULT_OP_CLASS = "chat"

# The lanes of one tool. Their requests all have the same form, so a model that
# refuses one (400, 413, 422) refuses the next one too. In a chat every request
# has its own form, and a refusal says nothing about the next.
FIXED_FORM_OPS = ("retain", "consolidation", "reflect", "evolve")

# The two lanes whose answer must be JSON even when the request names no
# schema. Every other lane is plain text: chat, a raw model id ("generic"), or
# an op_class of your own.
_JSON_ANSWER_OPS = ("retain", "consolidation")

# The length of a usual request in characters. Fixed numbers: if they followed the
# real requests, the choice of a model would change its own test.
# A chat has no usual length, so its question stays short.
PAD_CHARS = {"chat": 0, "retain": 13000, "consolidation": 33000,
             "reflect": 32000, "evolve": 400}

# Lanes that are filled up with JSON and not with sentences.
_JSON_OPS = {"consolidation"}

_PROSE_FILLER = (
    "The library opens at nine now, so that people who work in the town can "
    "bring back their books before the first train leaves. ",
    "The reading room upstairs has twelve tables, and the two next to the "
    "window are always the first ones to fill up. ",
    "Every Tuesday the staff counts the books that came back, repairs the ones "
    "with loose pages and puts the others on the shelf. ",
)

_JSON_FACT = {
    "text": "The user prefers a table next to the window.",
    "context": "conversation between agent and user",
}


def _prose_filler(chars: int) -> str:
    """At most `chars` of text. Several sentences, since a model may skip one that repeats."""
    out: list[str] = []
    size = 0
    i = 0
    while True:
        sentence = _PROSE_FILLER[i % len(_PROSE_FILLER)]
        if size + len(sentence) > chars:
            break
        out.append(sentence)
        size += len(sentence)
        i += 1
    return "".join(out)


def _json_filler(chars: int) -> str:
    """At most `chars` of whole JSON objects, so that nothing is cut in the middle."""
    out: list[str] = []
    size = 0
    i = 0
    while True:
        fact = dict(_JSON_FACT)
        fact["text"] = f"{_JSON_FACT['text']} (observation {i})"
        chunk = json.dumps(fact, separators=(",", ":"))
        need = len(chunk) + (1 if out else 0)
        if size + need > chars:
            break
        out.append(chunk)
        size += need
        i += 1
    return " ".join(out)


def probe_messages(op_class: str) -> list[dict]:
    """The test question of a lane, filled up to its usual length."""
    base = PROMPTS.get(op_class, PROMPTS["chat"])
    messages = [dict(m) for m in base]
    pad = PAD_CHARS.get(op_class, 0)
    if pad:
        user_idx = max(i for i, m in enumerate(messages) if m["role"] == "user")
        body = messages[user_idx]["content"]
        if len(body) < pad:
            room = pad - len(body)
            filler = (_json_filler(room) if op_class in _JSON_OPS
                      else _prose_filler(room))
            sep = "\n" if op_class in _JSON_OPS else "\n\n"
            messages[user_idx]["content"] = body + sep + filler
    return messages


def _is_message(message) -> bool:
    """`content` is a text or null, `tool_calls` a list of objects or null."""
    if not isinstance(message, dict) or not isinstance(message.get("content"), str | None):
        return False
    calls = message.get("tool_calls") or []
    return isinstance(calls, list) and all(isinstance(c, dict) for c in calls)


def _first_message(response) -> dict:
    """The message of the first choice, or {} when a choice is not in the OpenAI form."""
    try:
        messages = [choice["message"] for choice in response["choices"]]
    except (KeyError, TypeError):
        return {}
    return messages[0] if messages and all(map(_is_message, messages)) else {}


def parse_content(response) -> Optional[str]:
    return _first_message(response).get("content")


def _has_tool_call(message: dict) -> bool:
    """With tools, an answer without text is a right one."""
    calls = message.get("tool_calls") or []
    return bool(calls) and all(
        isinstance(c.get("function") or c.get("custom"), dict) for c in calls)


def _strip_fences(text: str) -> str:
    """The text without the ``` lines that some models put around JSON."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1] if "\n" in t else t[3:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


_JSON_TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool,
    "integer": int, "number": (int, float), "null": type(None),
}


def caller_schema(request_body: Optional[dict]) -> Optional[dict]:
    """The JSON schema of the request, or None. It counts more than the rule of the lane."""
    if not isinstance(request_body, dict):
        return None
    rf = request_body.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") != "json_schema":
        return None
    js = rf.get("json_schema")
    schema = js.get("schema") if isinstance(js, dict) else None
    return schema if isinstance(schema, dict) else None


def _type_ok(value, declared) -> bool:
    names = declared if isinstance(declared, list) else [declared]
    for name in names:
        py = _JSON_TYPES.get(name)
        if py is None:
            return True            # a type that is not known here
        if isinstance(value, bool) and name in ("integer", "number"):
            continue               # True is an int in Python, but not in JSON
        if isinstance(value, py):
            return True
    return False


def check_against_schema(parsed, schema: dict) -> tuple[bool, str]:
    """Does the top level fit: type, required keys, type and allowed values of each key?
    What is deeper is left to the caller, who checks it anyway."""
    top = schema.get("type")
    if top is not None and not _type_ok(parsed, top):
        return False, f"schema: top-level is not {top}"
    if not isinstance(parsed, dict):
        return True, "ok"
    missing = [k for k in schema.get("required", []) if k not in parsed]
    if missing:
        return False, f"schema: missing required {', '.join(missing)}"
    for key, prop in (schema.get("properties") or {}).items():
        if key not in parsed or not isinstance(prop, dict):
            continue
        if "type" in prop and not _type_ok(parsed[key], prop["type"]):
            return False, f"schema: {key} is not {prop['type']}"
        if "enum" in prop and parsed[key] not in prop["enum"]:
            return False, f"schema: {key} not in enum"
    return True, "ok"


def check_fidelity(response, op_class: str,
                   request_body: Optional[dict] = None) -> tuple[bool, str]:
    """Is this an answer? Returns (yes, reason). A model can send anything, so no form
    of it may end in an exception.

    There must be text or a tool call. With a schema, the text must be JSON that fits.
    The two JSON lanes have a fixed form, and an empty `creates`, `updates` and
    `deletes` is a right answer there: nothing had to change."""
    message = _first_message(response)
    if not message:
        return False, "the answer is not in the OpenAI form"
    content = message.get("content")
    if not content or not content.strip():
        if _has_tool_call(message):
            return True, "ok"
        return False, "empty content (reasoning-only or no output)"

    if op_class not in _JSON_ANSWER_OPS and caller_schema(request_body) is None:
        return True, "ok"

    try:
        parsed = json.loads(_strip_fences(content))
    except (ValueError, RecursionError):
        return False, "content is not valid JSON (markdown/prose leak)"

    schema = caller_schema(request_body)
    if schema is not None:
        try:
            return check_against_schema(parsed, schema)
        except (AttributeError, TypeError):
            return True, "ok"      # the schema of the request is broken, not the answer

    if op_class == "consolidation":
        if not isinstance(parsed, dict):
            return False, "consolidation: JSON is not an object"
        keys = ("creates", "updates", "deletes")
        present = [k for k in keys if k in parsed]
        if not present:
            return False, ("consolidation: missing creates/updates/deletes "
                           "envelope")
        bad = [k for k in present if not isinstance(parsed[k], list)]
        if bad:
            return False, f"consolidation: {', '.join(bad)} is not a list"
        return True, "ok"

    if isinstance(parsed, list):
        facts = parsed
    elif isinstance(parsed, dict):
        facts = parsed.get("facts")
    else:
        return False, "JSON is neither object nor array"
    if not isinstance(facts, list) or not facts:
        return False, "missing/empty `facts` list"
    return True, "ok"
