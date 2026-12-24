"""Model Mesh in front of a fake provider. No key, no internet.

The fake provider lists four models. Three of them fail, each in its own way.
This script starts both servers, asks auto/chat twice, prints what the provider
saw, and stops both.

    python examples/failover.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# What each model does with a request.
MODELS = {
    "demo/atlas-120b": "503 overloaded",
    "demo/birch-70b": "404 retired",
    "demo/cedar-31b": "no answer within 1 second",
    "demo/dune-8b": "200 answers",
}


class Provider(BaseHTTPRequestHandler):
    def do_GET(self):
        self.reply(200, {"data": [{"id": name} for name in MODELS]})

    def do_POST(self):
        name = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        print(f"  {name:16} {MODELS[name]}", flush=True)
        if MODELS[name].startswith("no answer"):
            time.sleep(2)
        elif MODELS[name].startswith("200"):
            message = {"role": "assistant", "content": f"Hello from {name}."}
            self.reply(200, {"object": "chat.completion", "model": name,
                             "choices": [{"index": 0, "message": message,
                                          "finish_reason": "stop"}]})
        else:
            code, reason = MODELS[name].split()
            self.reply(int(code), {"error": reason})

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def ask(url):
    body = {"model": "auto/chat",
            "messages": [{"role": "user", "content": "Say hello."}]}
    request = urllib.request.Request(url + "/v1/chat/completions",
                                     json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def main():
    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=provider.serve_forever, daemon=True).start()
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]

    with tempfile.TemporaryDirectory() as home:
        Path(home, "config.yaml").write_text(f"""
listen: {{port: {port}}}
provider:
  name: demo
  base_url: http://127.0.0.1:{provider.server_port}/v1
  api_key_env: DEMO_KEY
router: {{request_timeout_s: 1}}
""")
        with open(Path(home, "server.log"), "w+") as log:
            mesh = subprocess.Popen([sys.executable, "-m", "model_mesh.app"],
                                    env={**os.environ, "MESH_HOME": home},
                                    stdout=log, stderr=log)
            try:
                url = f"http://127.0.0.1:{port}"
                for _ in range(100):
                    try:
                        urllib.request.urlopen(url + "/v1/models", timeout=5).close()
                        break
                    except OSError:
                        time.sleep(0.1)
                else:
                    log.seek(0)
                    sys.exit("the server did not start:\n" + log.read())
                for turn in ("First", "Second"):
                    print(f"{turn} request to auto/chat", flush=True)
                    print(f"  Answer: {ask(url)}")
            finally:
                mesh.terminate()
                mesh.wait()
    provider.shutdown()


if __name__ == "__main__":
    main()
