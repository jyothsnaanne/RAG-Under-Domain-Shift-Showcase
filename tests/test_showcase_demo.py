"""Showcase demo core (offline): known test questions, live fallback to the saved answer, errors, validation, page."""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import showcase_demo as sd


@dataclass
class P:
    chunk_id: str
    text: str
    score: float = 1.0


@dataclass
class Read:
    text: str
    score: float
    chunk_id: str


@dataclass
class Gen:
    answer: str
    source_chunk_id: str
    input_tokens: int = 100
    output_tokens: int = 5
    cost_usd: float = 0.0001


class Retriever:
    def search(self, question, k=5):
        return [P("c#0", "Kinetic friction opposes motion."), P("c#1", "The BCoV genome has 30,847 nucleotides.")]


SAVED_ROW = {"pred": "30,847 nucleotides", "source_chunk_id": "c#1"}
SAVED = {"covidqa": {sd.norm("How many nucleotides?"): {
    "reference": "30,847", "gold_chunk_ids": ["c#1"], "group": "both right", "bertscore": {"non_generative": 100, "generative": 71},
    "non_generative": {}, "generative": SAVED_ROW}}, "squad": {}}


def app(rag, offline=False):
    return sd.Showcase({d: Retriever() for d in sd.DOMAINS}, {d: type("R", (), {"answer": lambda s, q, p: Read("30,847", 9.5, "c#1")})() for d in sd.DOMAINS},
                       rag, SAVED, {"covidqa": {}, "squad": {}}, offline)


def test_known_question_shows_reference_group_bertscore_and_gold_passage():
    out = app(lambda d, q, p: Gen("30,847 nucleotides", "c#1")).ask("covidqa", "How many nucleotides?")
    assert out["known"] and out["reference"] == "30,847" and out["group"] == "both right" and out["bertscore"]["generative"] == 71
    assert out["gold_retrieved"] is True and [p["is_gold"] for p in out["passages"]] == [False, True]
    assert out["non_generative"]["answer"] == "30,847" and out["generative"]["mode"] == "live"


def test_live_failure_falls_back_to_the_saved_answer_and_says_so():
    def boom(d, q, p):
        raise TimeoutError("no internet")

    out = app(boom).ask("covidqa", "How many nucleotides?")
    assert out["generative"]["answer"] == "30,847 nucleotides" and "live call failed: TimeoutError" in out["generative"]["mode"]


def test_typed_question_has_no_reference_and_a_live_failure_is_an_error_not_a_crash():
    ok = app(lambda d, q, p: Gen("an answer", "c#0")).ask("squad", "Something new?")
    assert not ok["known"] and "reference" not in ok and ok["generative"]["answer"] == "an answer"

    def boom(d, q, p):
        raise RuntimeError("x")

    bad = app(boom).ask("squad", "Something new?")
    assert bad["generative"]["mode"] == "error" and "RuntimeError" in bad["generative"]["error"]


def test_offline_never_calls_the_generative_model():
    def forbidden(d, q, p):
        raise AssertionError("must not be called offline")

    a = app(forbidden, offline=True)
    assert a.ask("covidqa", "How many nucleotides?")["generative"]["mode"].startswith("saved answer")
    assert a.ask("squad", "New question?")["generative"]["mode"] == "error"


def test_validation_and_page_server():
    assert sd.validate({"domain": "squad", "question": "  q  "}) == ("squad", "q")
    for bad in ({"domain": "x", "question": "q"}, {"domain": "squad", "question": ""}, {"domain": "squad", "question": "x" * 501}):
        with pytest.raises(ValueError):
            sd.validate(bad)

    from http.server import ThreadingHTTPServer
    from threading import Thread
    from urllib.request import Request, urlopen

    page = Path(sd.__file__).with_name("showcase_demo.html").read_text(encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), sd.make_handler(app(lambda d, q, p: Gen("a", "c#0")), page))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        html = urlopen(base + "/", timeout=5).read().decode("utf-8")
        assert "__DOMAINS__" not in html and "A: SQuAD" in html and "Non-generative" in html
        assert "groups" in json.loads(urlopen(base + "/api/samples", timeout=5).read())
        req = Request(base + "/api/ask", data=json.dumps({"domain": "covidqa", "question": "How many nucleotides?"}).encode(),
                      headers={"Content-Type": "application/json"})
        assert json.loads(urlopen(req, timeout=5).read())["reference"] == "30,847"
    finally:
        server.shutdown()
