#!/usr/bin/env python3
"""Exercise a real authenticated control plane against a disposable native server."""

import argparse
import contextlib
import http.cookiejar
import http.server
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[1]
API_KEY = "control-plane-fixture-dataplane"
ACCESS_KEY = "control-plane-fixture-login"


class Embeddings(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/embeddings":
            self.send_error(404)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        inputs = payload["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        data = json.dumps({"data": [{"index": index, "embedding": [1.0, 0.0, 0.0]} for index in range(len(inputs))], "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


def unused_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def request(opener, url, method="GET", body=None, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, method=method, headers=headers, data=None if body is None else json.dumps(body).encode())
    try:
        response = opener.open(request, timeout=10)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, response.read()


def wait_for(opener, url, process):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service exited while awaiting {url}")
        try:
            status, body = request(opener, url)
            if status == 200:
                return json.loads(body)
        except (OSError, ValueError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Service did not become ready at {url}")


@contextlib.contextmanager
def service(command, environment, directory, log_path):
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, env=environment, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/hindsight-api")
    parser.add_argument("--control-plane", type=Path, default=ROOT / "hindsight/hindsight-control-plane/standalone/server.js")
    args = parser.parse_args()
    database = os.environ.get("HINDSIGHT_STORAGE_TEST_URL")
    if not database:
        parser.error("Set HINDSIGHT_STORAGE_TEST_URL to a disposable PostgreSQL 18 database")
    api_port, ui_port = unused_port(), unused_port()
    api_url, ui_url = f"http://127.0.0.1:{api_port}", f"http://localhost:{ui_port}"
    schema = f"hs_control_plane_{uuid.uuid4().hex}"
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("HINDSIGHT_API_", "HINDSIGHT_CP_"))}
    with tempfile.TemporaryDirectory(prefix="hs-control-plane-") as temporary:
        temp = Path(temporary)
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Embeddings) as stub:
            thread = threading.Thread(target=stub.serve_forever, daemon=True)
            thread.start()
            try:
                api_env = environment | {
                    "HINDSIGHT_API_DATABASE_URL": database,
                    "HINDSIGHT_API_DATABASE_SCHEMA": schema,
                    "HINDSIGHT_API_HOST": "127.0.0.1",
                    "HINDSIGHT_API_PORT": str(api_port),
                    "HINDSIGHT_API_LLM_PROVIDER": "none",
                    "HINDSIGHT_API_EMBEDDINGS_PROVIDER": "openai",
                    "HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL": f"http://127.0.0.1:{stub.server_port}/v1",
                    "HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY": "fixture",
                    "HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS": "3",
                    "HINDSIGHT_API_RERANKER_PROVIDER": "rrf",
                    "HINDSIGHT_API_ENABLE_TEMPORAL_RETRIEVAL": "false",
                    "HINDSIGHT_API_WORKER_ENABLED": "false",
                    "HINDSIGHT_API_TENANT_EXTENSION": "api-key",
                    "HINDSIGHT_API_TENANT_API_KEY": API_KEY,
                }
                ui_env = environment | {
                    "HOSTNAME": "localhost", "PORT": str(ui_port),
                    "HINDSIGHT_CP_DATAPLANE_API_URL": api_url,
                    "HINDSIGHT_CP_DATAPLANE_API_KEY": API_KEY,
                    "HINDSIGHT_CP_ACCESS_KEY": ACCESS_KEY,
                }
                client = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
                with service([str(args.binary.resolve())], api_env, temp, temp / "api.log") as api:
                    wait_for(client, api_url + "/health", api)
                    assert request(client, api_url + "/v1/default/banks")[0] == 401
                    status, body = request(client, api_url + "/v1/default/banks/ui-smoke", "PUT", {"name": "UI smoke bank"}, API_KEY)
                    assert status == 200, (status, body)
                    with service(["node", str(args.control_plane.resolve())], ui_env, args.control_plane.resolve().parent, temp / "ui.log") as ui:
                        health = wait_for(client, ui_url + "/api/health", ui)
                        assert health["dataplane"]["status"] == "connected", health
                        assert request(client, ui_url + "/api/banks")[0] == 401
                        assert request(client, ui_url + "/api/auth/login", "POST", {"key": "incorrect"})[0] == 401
                        assert request(client, ui_url + "/api/auth/login", "POST", {"key": ACCESS_KEY})[0] == 200
                        status, body = request(client, ui_url + "/api/banks?limit=2")
                        assert status == 200 and "ui-smoke" in body.decode(), (status, body)
                        status, body = request(client, ui_url + "/banks/ui-smoke")
                        assert status == 200 and b"<html" in body.lower(), (status, body[:100])
                        assert request(client, ui_url + "/api/auth/logout", "POST")[0] == 200
                        assert request(client, ui_url + "/api/banks")[0] == 401
                print("Authenticated control-plane health, login, bank listing, page rendering and logout passed.")
            except Exception:
                for log in (temp / "api.log", temp / "ui.log"):
                    if log.exists():
                        print(log.name, log.read_text(errors="replace")[-4000:])
                raise
            finally:
                stub.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
