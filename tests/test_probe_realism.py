"""A test question stands for the real work, so it has the same length and the same form.

A short one only measures how long the queue is.
"""

import json

import pytest

from model_mesh.opclass import (
    PAD_CHARS,
    PROMPTS,
    _json_filler,
    _prose_filler,
    check_fidelity,
    probe_messages,
)

# The usual length of a request in characters. It also stands in opclass.py. Written down
# twice, so that a change there fails here.
USUAL_CHARS = {"retain": 12500, "consolidation": 33000, "reflect": 32000, "evolve": 300}
LANES = ("retain", "consolidation", "reflect", "evolve")


def _user_body(op_class):
    msgs = probe_messages(op_class)
    idx = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    return msgs[idx]["content"]


# --- the length

@pytest.mark.parametrize("op_class", LANES)
def test_probe_size_tracks_its_own_measured_real_traffic(op_class):
    """Within 30 % of the usual length."""
    usual = USUAL_CHARS[op_class]
    actual = len(_user_body(op_class))
    assert actual >= usual * 0.7
    assert actual <= usual * 1.3


def test_pad_targets_are_not_flat():
    """One length for all would be too short for some lanes and too long for others."""
    assert len(set(PAD_CHARS.values())) > 1
    for lane in ("consolidation", "reflect"):
        assert PAD_CHARS[lane] > PAD_CHARS["evolve"] * 10


def test_evolve_probe_is_not_wastefully_large():
    actual = len(_user_body("evolve"))
    assert actual <= 2000


def test_every_lane_has_a_pad_target():
    for op_class in PROMPTS:
        assert op_class in PAD_CHARS


# --- the form

def test_json_lane_filler_is_a_parseable_json_stream():
    """Nothing is cut in the middle. That would test how a model copes with a broken text."""
    raw = _json_filler(4000)
    dec = json.JSONDecoder()
    idx, n = 0, 0
    while idx < len(raw):
        while idx < len(raw) and raw[idx] == " ":
            idx += 1
        if idx >= len(raw):
            break
        obj, idx = dec.raw_decode(raw, idx)   # raises when something is cut
        assert isinstance(obj, dict)
        n += 1
    assert n > 10


def test_json_filler_never_exceeds_its_budget():
    for budget in (200, 1000, 5000, 33000):
        assert len(_json_filler(budget)) <= budget


def test_prose_filler_never_exceeds_its_budget():
    for budget in (200, 1000, 12000):
        assert len(_prose_filler(budget)) <= budget


def test_prose_filler_cycles_rather_than_repeating_one_sentence():
    """A model can skip a sentence that repeats."""
    from model_mesh.opclass import _PROSE_FILLER
    filler = _prose_filler(4000)
    present = [s for s in _PROSE_FILLER if s in filler]
    assert len(present) >= 2


def test_only_consolidation_gets_json_padding():
    """This looks at the filler and not at the start of the text, which is prose in every
    lane."""
    from model_mesh.opclass import PROMPTS as _P
    for op_class in ("retain", "reflect", "evolve"):
        base = _P[op_class]
        idx = max(i for i, m in enumerate(base) if m["role"] == "user")
        head = base[idx]["content"]
        body = _user_body(op_class)
        assert body.startswith(head)
        filler = body[len(head):]
        assert filler
        dec = json.JSONDecoder()
        probe = filler.lstrip("\n ")
        # It is no JSON, and it has real sentences.
        with pytest.raises(ValueError):
            dec.raw_decode(probe)
        assert probe.count(". ") >= 2


def test_consolidation_body_stays_valid_across_the_seam():
    body = _user_body("consolidation")
    head, _, tail = body.partition("\n")
    envelope = json.loads(head)
    assert "facts" in envelope and "observations" in envelope
    dec = json.JSONDecoder()
    idx = 0
    while idx < len(tail):
        while idx < len(tail) and tail[idx] == " ":
            idx += 1
        if idx >= len(tail):
            break
        obj, idx = dec.raw_decode(tail, idx)
        assert "text" in obj


@pytest.mark.parametrize("op_class", LANES)
def test_padded_probe_still_passes_its_own_checker(op_class):
    """The right answer to the test question passes the check, and the filler leaves the system
    text alone."""
    msgs = probe_messages(op_class)
    if op_class == "reflect":
        reply = {"choices": [{"message": {"content": "A grounded prose answer."}}]}
    elif op_class == "consolidation":
        reply = {"choices": [{"message": {
            "content": '{"creates": [], "updates": [], "deletes": []}'}}]}
    else:
        reply = {"choices": [{"message": {
            "content": '{"facts": ["one", "two"]}'}}]}
    ok, why = check_fidelity(reply, op_class)
    assert ok, why
    assert msgs[0]["content"] == PROMPTS[op_class][0]["content"]


def test_probe_messages_does_not_mutate_the_prompt_table():
    """Otherwise the second test question would be longer than the first."""
    first = _user_body("consolidation")
    second = _user_body("consolidation")
    assert len(first) == len(second)


def test_padding_never_shrinks_a_body():
    for op_class in LANES:
        base = PROMPTS[op_class]
        idx = max(i for i, m in enumerate(base) if m["role"] == "user")
        assert len(_user_body(op_class)) >= len(base[idx]["content"])
