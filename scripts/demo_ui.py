"""Local demo page for the deployed API: type a question, see plain RAG and the agent side by side.

  python scripts/demo_ui.py            # then open http://127.0.0.1:8765

The page calls YOUR local server, which calls the live API (API Gateway -> Lambda -> Knowledge Base / AgentCore).
The API key is read from API Gateway when the server starts, kept in memory, and never sent to the browser.
The server listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SYSTEMS = ("rag", "agent")
COLLECTIONS = ("medical", "wikipedia")
SAMPLES = [
    ("medical", "How many nucleotides does bovine coronavirus contain?"),
    ("wikipedia", "What has to accounted for that causes no net force being the cause of constant velocity motion?"),
    ("wikipedia", "What is the capital of the moon?"),
]


def validate_ask(body: dict) -> tuple[str, str, str]:
    """Check what the browser sent. Returns (system, question, collection) or raises ValueError."""
    system, collection = body.get("system"), body.get("collection")
    question = str(body.get("question", "")).strip()
    if system not in SYSTEMS:
        raise ValueError("system must be rag or agent")
    if collection not in COLLECTIONS:
        raise ValueError("collection must be medical or wikipedia")
    if not 1 <= len(question) <= 500:
        raise ValueError("question must be 1-500 characters")
    return system, question, collection


def call_api(url: str, key: str, system: str, question: str, collection: str) -> tuple[int, dict]:
    payload = {"question": question, "collection": collection, "system": system, "include_trace": system == "agent"}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": key})
    try:
        return 200, json.loads(urllib.request.urlopen(req, timeout=90).read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except json.JSONDecodeError:
            return e.code, {"error": f"HTTP {e.code}"}
    except (urllib.error.URLError, TimeoutError) as e:
        return 504, {"error": f"could not reach the API ({type(e).__name__})"}


def make_handler(api_url: str, api_key: str):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                page = Path(__file__).with_name("demo_ui.html").read_text(encoding="utf-8")
                page = page.replace("__SAMPLES__", json.dumps(SAMPLES))
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, b"not found", "text/plain")
            try:
                length = min(int(self.headers.get("Content-Length", 0)), 4096)
                system, question, collection = validate_ask(json.loads(self.rfile.read(length) or b"{}"))
            except (ValueError, json.JSONDecodeError) as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            status, body = call_api(api_url, api_key, system, question, collection)
            self._send(200 if status == 200 else status, json.dumps(body).encode("utf-8"), "application/json")

        def log_message(self, fmt, *args):  # quiet console: questions are not logged
            pass

    return Handler


def main() -> None:
    import boto3

    p = argparse.ArgumentParser()
    p.add_argument("--stack-outputs", default="logs/stack-outputs.json")
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    out = json.loads(Path(a.stack_outputs).read_text(encoding="utf-8"))["RagDomainShift"]
    key = boto3.client("apigateway", region_name=a.region).get_api_key(apiKey=out["ApiKeyId"], includeValue=True)["value"]
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(out["ApiUrl"], key))
    print(f"Demo page: http://127.0.0.1:{a.port}   (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
