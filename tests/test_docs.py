"""The README and the docs must say what the code does.

Each number, setting, link and piece of output that a reader relies on is
compared with its source, so a change to one without the other fails here.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from model_mesh.config import DEFAULTS
from model_mesh.index import SCORE_RECENT_N
from model_mesh.router import Router, RouterConfig

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text()
SETTINGS = (REPO / "docs" / "settings.md").read_text()
PAGES = [REPO / "README.md", REPO / "SECURITY.md", REPO / "llms.txt", *sorted((REPO / "docs").glob("*.md"))]
ROWS = re.findall(r"^\| `(\w+)\.(\w+)` \| `(.*?)` \|", SETTINGS, re.MULTILINE)


def test_the_readme_shows_what_the_example_prints():
    run = subprocess.run([sys.executable, "examples/failover.py"], cwd=REPO,
                         capture_output=True, text=True, timeout=60)
    assert (run.returncode, run.stderr) == (0, "")
    assert f"```text\n{run.stdout}```" in README


def test_the_numbers_in_the_readme_are_the_shipped_ones():
    cfg = RouterConfig(**DEFAULTS["router"])
    one_try = f"{cfg.request_timeout_for('chat'):.0f} seconds"
    assert cfg.breaker_threshold == 3
    for text in (
        f"an empty answer or {one_try} without one",
        f"A model that hangs costs about {one_try}",
        f"{cfg.max_attempts + cfg.reprobe_top_n + cfg.sweep_max_models} have failed "
        f"or {cfg.total_budget_s:.0f} seconds are over",
        f"left out for {cfg.breaker_cooldown_s:.0f} seconds, then longer, "
        f"up to {cfg.breaker_cooldown_max_s / 60:.0f} minutes",
        f"up to {cfg.provider_pause_max_s:.0f} seconds",
        f"last {SCORE_RECENT_N} tries",
        "http://{host}:{port}/v1".format(**DEFAULTS["listen"]),
        DEFAULTS["provider"]["api_key_env"],
    ):
        assert text in README, text


@pytest.mark.parametrize("section,key,shown", ROWS, ids=[f"{s}.{k}" for s, k, _ in ROWS])
def test_the_settings_page_shows_the_shipped_default(section, key, shown):
    assert yaml.safe_load(shown) == DEFAULTS[section][key]


def test_the_settings_page_lists_every_router_setting():
    assert {k for s, k, _ in ROWS if s == "router"} == set(DEFAULTS["router"])


def test_the_routing_page_names_every_rule():
    page = (REPO / "docs" / "routing.md").read_text()
    assert re.findall(r"^\| `(\w+)` \|", page, re.MULTILINE) == list(Router.EXCLUSION_REASONS)


def test_the_advice_on_time_limits_holds_for_the_defaults():
    r = DEFAULTS["router"]
    limits = [r["request_timeout_s"], *r["request_timeout_s_by_op_class"].values()]
    assert all(2 * limit < r["total_budget_s"] for limit in limits)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_between_the_pages_lead_somewhere(page):
    for target in re.findall(r"\]\((?!https?:)([^)]+)\)", page.read_text()):
        name, _, anchor = target.partition("#")
        file = (page.parent / name) if name else page
        assert file.is_file(), target
        if anchor:
            slugs = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                     for h in re.findall(r"^#+ (.+)$", file.read_text(), re.MULTILINE)]
            assert anchor in slugs, target


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_no_page_names_a_person_or_a_machine(page):
    assert not re.search(r"/Users/|/home/|[\w.]+@[\w-]+\.\w+", page.read_text())
