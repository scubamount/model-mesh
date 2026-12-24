"""Config keys must be load-bearing, and state must move as one unit.

`listen` shipped in DEFAULTS while the launchd plist passed --host/--port to
uvicorn on the command line. Config and reality were two sources of truth:
editing config.yaml moved nothing, and the key read as supported (audit
2026-08-25). A knob nobody reads is worse than no knob — it documents a
capability that does not exist.
"""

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
    """The serving address must come from config, not from plist arguments."""
    src = (REPO / "model_mesh" / "app.py").read_text()
    tree = ast.parse(src)
    main = next(
        (n for n in tree.body
         if isinstance(n, ast.FunctionDef) and n.name == "main"),
        None,
    )
    assert main is not None, (
        "app.main() is gone. It is the entrypoint the launchd plist calls; "
        "without it the plist must hardcode host/port again and `listen` dies."
    )
    body = ast.unparse(main)
    assert "listen" in body, "main() no longer reads CFG['listen']"
    assert "uvicorn.run" in body, "main() no longer starts the server"


def test_installer_does_not_hardcode_the_listen_address():
    """The plist must not pass --host/--port: that is what orphaned `listen`."""
    text = INSTALLER.read_text()
    for flag in ("--host", "--port"):
        assert flag not in text, (
            f"installer passes {flag} to the server again — the listen address "
            f"is config's job, or config.yaml silently stops working"
        )


def test_installer_adopts_an_existing_install():
    """Reinstall must reuse the machine's existing label prefix and state dir.

    Forcing the default prefix would load a SECOND daemon against the same port
    while the first kept running, and strand the old mesh.db — learned state
    (sample history, breaker states, EOL marks) that nothing regenerates.
    """
    text = INSTALLER.read_text()
    assert "ADOPTED_PREFIX" in text and "ADOPTED_HOME" in text, (
        "installer lost its adoption arm; a reinstall would fork the install"
    )
    assert "*.model-mesh.plist" in text, (
        "adoption must DISCOVER the existing agent from the filesystem rather "
        "than matching a hardcoded label list"
    )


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
    """db, config and key-fallback must derive from one root, so MESH_HOME
    cannot relocate half an install."""
    from model_mesh.config import STATE_DIR

    assert str(DEFAULTS[key]).startswith(str(STATE_DIR)), (
        f"{key} escaped the state dir; MESH_HOME would move config but leave "
        f"{key} behind"
    )


def test_mesh_home_relocates_every_state_path():
    """Behavioral check, in a child process: the module reads MESH_HOME at
    import time, so this cannot be proven by re-importing in-process."""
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
        assert path.startswith("/tmp/mesh-relocation-probe"), (
            f"{path} ignored MESH_HOME — state would split across two dirs"
        )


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
    """RunAtLoad fires the discovery curl at login, usually before the daemon
    listens. Without a connect-refused retry it exits 7 and the pass is lost
    until the next interval (observed after the 2026-10-27 reboot)."""
    text = INSTALLER.read_text()
    job = text[text.index("$LABEL_DISCOVER.plist\" <<EOF"):]
    job = job[:job.index("\nEOF")]
    assert "<string>--retry-connrefused</string>" in job
    assert "<string>--retry</string>" in job
