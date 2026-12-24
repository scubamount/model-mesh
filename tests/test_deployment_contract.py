"""The installer and the settings: one place for the address, one folder for the state."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from model_mesh.config import DEFAULTS

REPO = Path(__file__).resolve().parents[1]
INSTALLER = REPO / "scripts" / "install-launchd.sh"


def test_listen_is_read_by_the_entrypoint():
    """The address comes from the settings and not from the command line."""
    src = (REPO / "model_mesh" / "app.py").read_text()
    tree = ast.parse(src)
    main = next(
        (n for n in tree.body
         if isinstance(n, ast.FunctionDef) and n.name == "main"),
        None,
    )
    assert main is not None
    body = ast.unparse(main)
    assert "listen" in body
    assert "uvicorn.run" in body


def test_installer_does_not_hardcode_the_listen_address():
    """With --host or --port in the plist, `listen` in config.yaml would have no effect."""
    text = INSTALLER.read_text()
    for flag in ("--host", "--port"):
        assert flag not in text


def test_installer_adopts_an_existing_install():
    """With other names, a second server would start on the same port, and the results of the
    first one would stay behind."""
    text = INSTALLER.read_text()
    assert "ADOPTED_PREFIX" in text and "ADOPTED_HOME" in text
    assert "*.model-mesh.plist" in text


def test_installer_escapes_the_folders_in_the_plists():
    """launchd can not read a file with a bare & from the name of a folder."""
    text = INSTALLER.read_text()
    plists = re.findall(r"<<EOF\n(.*?)\nEOF\n", text, re.DOTALL)
    assert len(plists) == 2
    assert not any(raw in p for p in plists for raw in ("$REPO_DIR", "$MESH_HOME"))
    xml = next(line for line in text.splitlines() if line.startswith("xml() "))
    out = subprocess.run(["sh", "-c", xml + '; xml "R&D <1>"'],
                         capture_output=True, text=True, check=True).stdout
    assert out == "R&amp;D &lt;1>"


@pytest.mark.parametrize("key", ["db_path"])
def test_state_paths_live_under_the_state_dir(key):
    """MESH_HOME moves everything or nothing."""
    from model_mesh.config import STATE_DIR

    assert str(DEFAULTS[key]).startswith(str(STATE_DIR))


def test_mesh_home_relocates_every_state_path():
    """In a process of its own, because the variable is read at the import."""
    code = (
        "from model_mesh.config import STATE_DIR, CONFIG_PATH, "
        "KEY_FALLBACK_FILE, DEFAULTS;"
        "print(STATE_DIR);print(CONFIG_PATH);"
        "print(DEFAULTS['db_path']);print(KEY_FALLBACK_FILE)"
    )
    env = dict(os.environ, MESH_HOME="/tmp/mesh-relocation-probe")
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True, env=env, cwd=REPO,
    ).stdout.split()
    assert len(out) == 4
    for path in out:
        assert path.startswith("/tmp/mesh-relocation-probe")


def test_a_new_start_ends_the_rests_for_the_last_key(tmp_path):
    """A key from the environment can only change with a new start."""
    from model_mesh.index import Index
    index = Index(tmp_path / "mesh.db")
    index.ensure_model("v/a")
    index.breaker_set("v/a", state="auth", cooldown_until=time.time() + 300)
    out = subprocess.run(
        [sys.executable, "-c",
         "import model_mesh.app as A; print(A.ROUTER.exclusion_reason('v/a', 'chat'))"],
        capture_output=True, text=True, check=True, cwd=REPO,
        env=dict(os.environ, MESH_HOME=str(tmp_path)),
    ).stdout
    assert out == "None\n"


def test_discovery_job_survives_boot_ordering():
    """At login the job usually starts before the server listens, so it has to try again."""
    text = INSTALLER.read_text()
    job = text[text.index("$LABEL_DISCOVER.plist\" <<EOF"):]
    job = job[:job.index("\nEOF")]
    assert "<string>--retry-connrefused</string>" in job
    assert "<string>--retry</string>" in job
