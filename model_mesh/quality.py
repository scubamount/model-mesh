"""The order of the models: which is up, which is larger, which is faster.

How good a model is can not be measured here, so its size is the guess, read from
the name. Whether it is up can be measured, and counts first: a large model that
does not answer loses to a small one that does. There is no combined score,
because a fast small model would win it against a slow large one.
"""

from __future__ import annotations

import re
from typing import Optional

# `120b` in `gpt-oss-120b`. The \b keeps out `a55b`, the active part of a
# mixture model such as `550b-a55b`.
_PARAM_RE = re.compile(r"\b(\d+(?:\.\d+)?)b\b")

_SIZE_WORDS = {
    "ultra": 5, "xxl": 5,
    "super": 4, "large": 4, "xl": 4,
    "medium": 3, "mid": 3,
    "mini": 2, "small": 2, "lite": 2, "flash": 2, "xs": 2,
    "nano": 1, "tiny": 1, "micro": 1,
}

# The middle, since new large models often come without a number.
DEFAULT_TIER = 3
MAX_TIER = 5

# From how many billion parameters on, and the level.
_PARAM_TIERS = ((100.0, 5), (45.0, 4), (18.0, 3), (7.0, 2))

# In the order of preference.
BUCKET_HEALTHY = 0     # answered lately, and quickly
BUCKET_OVERLOADED = 1  # answered lately, but slowly
BUCKET_UNKNOWN = 2     # not tried lately
BUCKET_FAILING = 3     # tried lately, never answered


def tier(model_id: str, overrides: Optional[dict] = None) -> int:
    """A guess at quality from 1 to 5: the setting, else the size, else a word, else 3."""
    if overrides:
        for key, val in overrides.items():
            if key == model_id:
                return max(1, min(MAX_TIER, int(val)))

    mid = model_id.lower()

    matches = _PARAM_RE.findall(mid)
    if matches:
        params = max(float(m) for m in matches)
        for threshold, t in _PARAM_TIERS:
            if params >= threshold:
                return t
        return 1

    for word, t in _SIZE_WORDS.items():
        if re.search(rf"\b{word}\b", mid):
            return t

    return DEFAULT_TIER


def largest_first(models: list[str], overrides: Optional[dict] = None) -> list[str]:
    """By size and name. The state does not count, since a test question asks for it."""
    return sorted(models, key=lambda m: (-tier(m, overrides), m))


def availability_bucket(score, overload_p95_ms: float) -> int:
    """How the model does at the moment. A slow answer counts as overload and not as
    bad quality: on a shared server it means that others are waiting too."""
    if score is None:
        return BUCKET_UNKNOWN
    if score.success_rate <= 0.0:
        return BUCKET_FAILING
    if score.p95_ms >= overload_p95_ms:
        return BUCKET_OVERLOADED
    return BUCKET_HEALTHY


def rank_key(
    model_id: str,
    score,
    overload_p95_ms: float,
    overrides: Optional[dict] = None,
) -> tuple:
    """The sort key: state, size, speed, and the name, so that the same evidence
    always gives the same order."""
    bucket = availability_bucket(score, overload_p95_ms)
    p95 = score.p95_ms if score is not None else 0.0
    return (bucket, -tier(model_id, overrides), p95, model_id)
