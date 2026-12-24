"""The settings: defaults in this file, changes in `config.yaml`.

The file lives in the state folder, `$MESH_HOME` or `~/.model-mesh`, next to the
results, the key file and the audit files. docs/settings.md explains each one.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

STATE_DIR = Path(os.environ.get("MESH_HOME", "~/.model-mesh")).expanduser()
CONFIG_PATH = STATE_DIR / "config.yaml"

# Parts of names of models that do not chat, in small letters. Everything else is tried,
# because a list of good names would be out of date with the next model.
_NON_TEXT = [
    # pictures
    "vl-", "-vl", "-vision", "vila", "fuyu", "kosmos", "neva", "deplot",
    "nvclip", "clip", "florence", "paddle", "ocr", "-parse", "depth",
    "dust3r", "segment", "optical", "molmo", "cosmos",
    # speech
    "asr", "tts", "speech", "riva", "parakeet", "canary", "audio", "-stt", "whisper",
    "transcribe", "realtime",
    # makes pictures or video
    "diffusion", "stable-", "sana", "flux", "-video", "consistory", "edify", "image",
    "dall-e", "sora-",
    # numbers instead of text
    "embed", "rerank", "-rank", "retriever", "genrm", "reward", "-bge", "bge-",
    # checks the text of others
    "safety", "guard", "shield", "topic-control", "jailbreak", "moderation",
    # one narrow field. `palmyra-med`, since `-med` is also in `mistral-medium`
    "bio", "protein", "esm", "dna", "chem", "molmim", "diffdock", "alphafold",
    "palmyra-med", "palmyra-fin", "weather", "earth",
    # finds names in a text, continues code
    "gliner", "starcoder",
]

DEFAULTS: dict = {
    "db_path": str(STATE_DIR / "mesh.db"),
    "listen": {"host": "127.0.0.1", "port": 8002},
    "provider": {
        "name": "nim",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
    },
    # The same values as in RouterConfig. A test compares them.
    "router": {
        "breaker_threshold": 3,
        "breaker_cooldown_s": 30.0,
        "breaker_cooldown_max_s": 300.0,
        "provider_pause_default_s": 5.0,
        "provider_pause_max_s": 60.0,
        "quota_backoff_base_s": 1.0,
        "quota_backoff_max_s": 1800.0,
        "quota_cooldown_floor_s": 10.0,
        "max_attempts": 8,
        "reprobe_top_n": 4,
        "sweep_on_total_miss": True,
        "sweep_max_models": 12,
        "request_timeout_s": 90.0,
        "probe_timeout_s": 45.0,
        # The memory tool sends long texts, so its lanes get more time. Twice this
        # must stay below total_budget_s, or a second model never gets its turn.
        "request_timeout_s_by_op_class": {"consolidation": 135.0,
                                          "reflect": 135.0,
                                          "retain": 135.0},
        "probe_timeout_s_by_op_class": {"consolidation": 100.0,
                                        "reflect": 100.0,
                                        "retain": 100.0},
        "min_success_rate": 0.5,
        "min_samples_for_floor": 4,
        "min_failures_for_thin_floor": 2,
        "min_useful_dial_s": 12.0,
        "fidelity_cooldown_base_s": 60.0,
        "fidelity_cooldown_max_s": 900.0,
        "max_p95_ms_for_eligibility": 75000.0,
        "total_budget_s": 280.0,
        "overload_p95_ms": 20000.0,
        "auth_cooldown_s": 300.0,
        "tier_overrides": {},
    },
    # Every probe is a request with the user's key, so a pass has a limit and
    # looks only at the models that would be asked first.
    "discovery": {"max_probes_per_pass": 25, "probe_top_n": 6},
    # Off, because it spends the user's quota on a timer.
    "scoring": {
        "enabled": False,
        "interval_s": 1800,     # seconds between two rounds
        "startup_delay_s": 10.0,  # seconds before the first
        "probe_top_n": 6,       # models per alias and round
    },
    "aliases": {
        # Any chat. The answer is plain text.
        "auto/chat": {
            "op_class": "chat",
            "include": [],
            "exclude": _NON_TEXT,
        },
        # For the memory tool Hindsight. Each lane has its own evidence: a model
        # can be good at one and bad at another.
        "auto/retain": {
            "op_class": "retain",
            "include": [],
            "exclude": _NON_TEXT + ["reasoning"],
        },
        "auto/consolidation": {
            "op_class": "consolidation",
            "include": [],
            "exclude": _NON_TEXT + ["reasoning"],
        },
        "auto/reflect": {
            "op_class": "reflect",
            "include": [],
            "exclude": _NON_TEXT + ["reasoning"],
        },
        # Long instructions, for example from DSPy.
        "auto/evolve": {
            "op_class": "evolve",
            "include": [],
            "exclude": _NON_TEXT,
        },
    },
}


def _deep_merge(base: dict, overlay: dict) -> dict:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path = CONFIG_PATH) -> dict:
    """The defaults with the settings of the file on top."""
    cfg = dict(DEFAULTS)
    if path.is_file() and yaml is not None:
        with path.open() as f:
            user = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, user)
        # An alias set to null in the file is switched off.
        cfg["aliases"] = {k: v for k, v in cfg["aliases"].items() if v is not None}
    return cfg


# A service does not get the variables of a shell, so the key can be in a file.
# It is read for each request: a new key works without a restart.
KEY_FALLBACK_FILE = Path(
    os.environ.get("MODEL_MESH_KEY_FALLBACK_FILE", str(STATE_DIR / ".env"))
).expanduser()


def resolve_api_key(env_var: str, fallback: Path = KEY_FALLBACK_FILE) -> str:
    """The key from the environment, or from a line `VAR=value` in the key file.

    ValueError when it can not be sent. The HTTP client would find that too, but its
    message holds the key, and messages go into the log and into answers."""
    key = os.environ.get(env_var, "").strip()
    if not key:
        try:
            for line in fallback.read_text(errors="replace").splitlines():
                line = line.strip()
                if line.startswith(f"{env_var}="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'").strip()
                    break
        except OSError:
            pass
    if not (key.isascii() and key.isprintable()):
        raise ValueError(f"the key in {env_var} has a line break or a character that no key has")
    return key
