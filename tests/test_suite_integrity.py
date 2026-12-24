"""Every file here has tests that pytest finds.

A file whose checks run only from its own `main()` would pass without checking anything.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent

# Only sample data. It has this name because it stands beside its tests.
HELPER_MODULES = {"test_stale_evidence_reprobe_fixtures.py"}


def _module_files() -> list[Path]:
    return sorted(
        p for p in TESTS_DIR.glob("test_*.py")
        if p.name != Path(__file__).name and p.name not in HELPER_MODULES
    )


def _top_level_defs(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


@pytest.mark.parametrize("path", _module_files(), ids=lambda p: p.name)
def test_module_defines_collectable_tests(path: Path) -> None:
    tree = ast.parse(path.read_text())
    funcs = [n.name for n in _top_level_defs(tree) if n.name.startswith("test_")]
    classes = [
        n.name for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name.startswith("Test")
    ]
    assert funcs or classes


@pytest.mark.parametrize("path", _module_files(), ids=lambda p: p.name)
def test_module_has_no_self_runner(path: Path) -> None:
    tree = ast.parse(path.read_text())
    runners = {n.name for n in _top_level_defs(tree)} & {"main", "run"}
    has_dunder_main = any(
        isinstance(n, ast.If)
        and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name)
        and n.test.left.id == "__name__"
        for n in tree.body
    )
    assert not (runners and has_dunder_main)
