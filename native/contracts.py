# SPDX-License-Identifier: Apache-2.0
"""Run the Python HTTP contracts over real sockets: python -m native.contracts."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import IPv4Address
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(
    os.environ.get("MESH_NATIVE_BIN", ROOT / "native/build/model-mesh")
).resolve()
LOOPBACK = str(IPv4Address(socket.INADDR_LOOPBACK))

# Only the endpoint tests in the mixed unit/HTTP modules.
CONTRACTS = [
    "test_http_contract.py",
    "test_chat.py",
    "test_status_evidence_survives_exclusion.py",
    "test_score_endpoint.py::test_score_endpoint_disabled_by_default",
    "test_exclusion_reasons.py::test_each_routed_request_appends_one_exclusion_record",
    "test_exclusion_reasons.py::test_mesh_status_publishes_reasons",
    "test_exclusion_reasons.py::test_mesh_exclusions_splits_by_request_outcome",
    "test_exclusion_reasons.py::test_mesh_exclusions_survives_malformed_lines",
    "test_exclusion_reasons.py::test_an_audit_write_failure_never_fails_the_request",
]
# These inspect Python Router state, load Python settings directly, or require a public bind.
NOT_HTTP = [
    "test_a_model_that_refuses_the_test_question_is_left_out",
    "test_a_wrong_key_ends_the_first_round_and_leaves_no_trace",
    "test_the_error_still_has_a_reason_when_every_model_rests",
    "test_an_alias_set_to_null_is_switched_off",
    "test_a_server_that_others_may_reach_can_have_any_name",
]


@contextmanager
def provider(app, refused):
    if refused:
        # A bound, non-listening socket times out on macOS. Close it for ECONNREFUSED.
        with socket.socket() as sock:
            sock.bind((LOOPBACK, 0))
            port = sock.getsockname()[1]
        yield port
        return

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/v1/models":
                return self.send_error(404)
            catalog = app.fetch_catalog
            if catalog.__module__.startswith("model_mesh."):
                return self.send_error(401)
            models = catalog(self.path, self.headers.get("Authorization"))
            if isinstance(models, set):
                models = {"data": [{"id": m} for m in sorted(models)]}
            self.respond(200, models)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            transport = app.ROUTER._transport
            if transport.__module__.startswith("model_mesh."):
                return self.send_error(401)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.respond(*transport(self.path, body, self.headers, 10))

    with HTTPServer((LOOPBACK, 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()


@contextmanager
def serve(home, port, config, env):
    (home / "config.yaml").write_text(json.dumps(config))
    log = home / "server.log"
    with log.open("wb") as output:
        child = subprocess.Popen(
            [BINARY], cwd=home, env=env, stdout=output, stderr=output
        )
    try:
        deadline = time.monotonic() + 5
        while child.poll() is None and time.monotonic() < deadline:
            with socket.socket() as sock:
                if sock.connect_ex((LOOPBACK, port)) == 0:
                    break
            time.sleep(0.01)
        else:
            raise RuntimeError(f"native startup failed: {log.read_text()[-2000:]}")
        yield
        if child.poll() is not None:
            raise RuntimeError(f"native server exited: {log.read_text()[-2000:]}")
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise


@pytest.fixture(autouse=True)
def native_client(request, tmp_path, monkeypatch):
    import fastapi.testclient
    import model_mesh.app as app

    case = request.node.originalname
    with socket.socket() as sock:
        sock.bind((LOOPBACK, 0))
        port = sock.getsockname()[1]

    # Some tests configure the app after entering TestClient; others open multiple
    # clients and expect the same live router. Start once, on the first request.
    with ExitStack() as stack:
        started = False

        def prepare(req):
            nonlocal started
            key = "NVIDIA_API_KEY"
            invalid = case == "test_a_key_that_can_not_be_sent_is_named_and_not_shown"
            if not invalid:
                (tmp_path / ".env").write_text(f"{key}={app.ROUTER._api_key()}\n")
            if started:
                return
            env = {"HOME": str(tmp_path), "MESH_HOME": str(tmp_path), "NO_PROXY": "*"}
            if invalid:
                env[key] = os.environ[key]
            if case == "test_an_audit_write_failure_never_fails_the_request":
                # Cause a real write failure instead of injecting an OSError.
                (tmp_path / "audit").touch()
            refused = case == "test_an_unreadable_model_list_is_named_in_the_error"
            upstream = stack.enter_context(provider(app, refused))
            config = {
                "listen": {"host": LOOPBACK, "port": port},
                "provider": {
                    "name": "nim",
                    "api_key_env": key,
                    "base_url": f"http://{LOOPBACK}:{upstream}/v1",
                },
                "db_path": str(app.INDEX.path),
                "aliases": app.CFG["aliases"],
                "router": asdict(app.ROUTER.cfg),
                "scoring": app.CFG.get("scoring", {}),
            }
            stack.enter_context(serve(tmp_path, port, config, env))
            started = True

        def client(application, **kwargs):
            return httpx.Client(
                base_url=f"http://{LOOPBACK}:{port}",
                trust_env=False,
                event_hooks={"request": [prepare]},
            )

        monkeypatch.setattr(fastapi.testclient, "TestClient", client)
        if hasattr(request.module, "TestClient"):
            monkeypatch.setattr(request.module, "TestClient", client)
        yield
        assert started, "contract sent no HTTP request"


if __name__ == "__main__":
    if not BINARY.is_file():
        sys.exit(f"Build {BINARY} or set MESH_NATIVE_BIN")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    args = [
        "-q",
        "-p",
        "no:cacheprovider",
        *(f"tests/{path}" for path in CONTRACTS),
        *(f"--deselect=tests/test_chat.py::{name}" for name in NOT_HTTP),
    ]
    with tempfile.TemporaryDirectory() as home:
        os.environ.update(
            HOME=home, MESH_HOME=home, NVIDIA_API_KEY="fixture-key", NO_PROXY="*"
        )
        sys.exit(pytest.main(args, plugins=[sys.modules[__name__]]))
