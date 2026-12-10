"""Run the README chat quickstart against a pinned checkpoint on one CUDA GPU."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from huggingface_hub import snapshot_download
import httpx


ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
CLI = [sys.executable, "-m", "eole.bin.main"]


def require_ready(response):
    response.raise_for_status()
    payload = response.json()
    if payload["status"] != "ready" or {"id": MODEL, "status": "ready", "required": True} not in payload["models"]:
        raise RuntimeError(f"Expected the preloaded model to be ready, got {payload}")


def wait_for_server(client, server):
    deadline = time.monotonic() + 120
    last_status = "no HTTP response"
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"The server exited during startup with status {server.returncode}")
        try:
            response = client.get("/ready", timeout=2)
        except httpx.TransportError as error:
            last_status = str(error)
        else:
            if response.status_code != 503:
                require_ready(response)
                return
            last_status = response.text
        time.sleep(0.5)
    raise RuntimeError(f"The server did not become ready within 120 seconds ({last_status})")


def check_routes(client):
    unknown = "unknown-smoke-test-model"
    responses = (
        client.post("/infer", json={"model": unknown, "inputs": "Hello"}),
        client.post("/unload_model", params={"model_id": unknown}),
    )
    for response in responses:
        if response.status_code != 404 or response.json().get("detail") != "Unknown model":
            raise RuntimeError(f"{response.request.url.path} returned {response.status_code}: {response.text}")

    # Check readiness before the chat request can reload a mistakenly evicted model.
    require_ready(client.get("/ready"))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Explain machine translation in one sentence."}],
            "max_tokens": 128,
            "temperature": 0,
        },
        timeout=90,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Expected a nonempty chat completion, got {response.text}")


def main():
    checkpoint = snapshot_download(
        "Qwen/Qwen3.5-0.8B",
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "merges.txt"],
    )
    with tempfile.TemporaryDirectory(prefix="eole-chat-smoke-") as directory:
        root = Path(directory)
        env = {**os.environ, "EOLE_MODEL_DIR": directory, "EOLE_TORCH_COMPILE": "0"}
        subprocess.run(
            CLI + ["convert", "HF", "--model_dir", checkpoint, "--output", str(root / MODEL)],
            cwd=ROOT,
            env=env,
            check=True,
            timeout=300,
        )

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        log = root / "serve.log"
        with log.open("w") as stream:
            server = subprocess.Popen(
                CLI + ["serve", "-c", "recipes/server/serve.example.yaml", "--host", "127.0.0.1", "--port", str(port)],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
                wait_for_server(client, server)
                check_routes(client)
        except Exception:
            print(log.read_text(errors="replace"), file=sys.stderr)
            raise
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    print("Chat quickstart passed: readiness, unknown-model 404s, and chat completion.")


if __name__ == "__main__":
    main()
