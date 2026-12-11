"""Demo page server: input validation and that the page never contains the API key (offline)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import demo_ui


def test_validate_ask_accepts_good_input_and_rejects_bad():
    assert demo_ui.validate_ask({"system": "rag", "question": "  What is ACE2? ", "collection": "medical"}) == ("rag", "What is ACE2?", "medical")
    for bad in ({"system": "admin", "question": "q", "collection": "medical"},
                {"system": "rag", "question": "q", "collection": "../etc"},
                {"system": "rag", "question": "", "collection": "medical"},
                {"system": "agent", "question": "x" * 501, "collection": "wikipedia"}):
        with pytest.raises(ValueError):
            demo_ui.validate_ask(bad)


def test_server_forwards_to_the_api_with_the_key_and_hides_it_from_the_page(monkeypatch):
    seen = {}

    def fake_call(url, key, system, question, collection):
        seen.update(url=url, key=key, system=system)
        return 200, {"answer": "ACE2"}

    monkeypatch.setattr(demo_ui, "call_api", fake_call)
    from http.server import ThreadingHTTPServer
    from threading import Thread
    from urllib.request import Request, urlopen

    server = ThreadingHTTPServer(("127.0.0.1", 0), demo_ui.make_handler("https://api.example/ask", "SECRET-KEY-123"))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        page = urlopen(base + "/", timeout=5).read().decode("utf-8")
        assert "SECRET-KEY-123" not in page and "Plain RAG vs agent" in page and "__SAMPLES__" not in page
        req = Request(base + "/api/ask", data=json.dumps({"system": "agent", "question": "q?", "collection": "medical"}).encode(),
                      headers={"Content-Type": "application/json"})
        assert json.loads(urlopen(req, timeout=5).read())["answer"] == "ACE2"
        assert seen == {"url": "https://api.example/ask", "key": "SECRET-KEY-123", "system": "agent"}
    finally:
        server.shutdown()
