"""A local HTTP server that speaks enough of the Gemini API to drive the real SDK."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from google import genai
from google.genai import types

from wordflow.client import LLM
from wordflow.tracing import Tracer


class FakeGemini:
    def __init__(self):
        self.replies = []  # queued lists of response parts
        self.requests = []
        self.errors = []  # queued error bodies, sent before any reply
        self.vector = lambda text: [1.0, 0.0]


def text(value):
    return [{"text": value if isinstance(value, str) else json.dumps(value)}]


def call(name, args, id="call-1", signature="c2ln"):
    return [{"functionCall": {"id": id, "name": name, "args": args}, "thoughtSignature": signature}]


@pytest.fixture
def gemini():
    fake = FakeGemini()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append((self.path, body))
            status = 200
            if fake.errors:
                payload = fake.errors.pop(0)
                status = payload["error"]["code"]
            elif "mbedContent" in self.path:
                texts = [r["content"]["parts"][0]["text"] for r in body.get("requests", [body])]
                payload = {"embeddings": [{"values": fake.vector(t)} for t in texts]}
            else:
                payload = {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": fake.replies.pop(0)},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 100,
                        "candidatesTokenCount": 20,
                        "thoughtsTokenCount": 5,
                    },
                }
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    ).start()
    fake.url = f"http://127.0.0.1:{server.server_port}"
    yield fake
    server.shutdown()
    server.server_close()


@pytest.fixture
def llm(gemini, tmp_path):
    client = genai.Client(api_key="test", http_options=types.HttpOptions(base_url=gemini.url))
    return LLM(
        model="gemini-3.5-flash-lite",
        tracer=Tracer(tmp_path / "traces.jsonl"),
        client=client,
    )
