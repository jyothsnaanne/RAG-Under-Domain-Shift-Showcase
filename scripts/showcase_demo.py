"""Class showcase demo: the two systems of the assignment, side by side, on your own computer.

  python scripts/showcase_demo.py             # then open http://127.0.0.1:8770
  python scripts/showcase_demo.py --offline   # no internet: the generative answer comes from the saved results

Pick a domain, then either type a question or click a test question from one of the four groups of the error analysis
(both right / only non-generative right / only generative right / both wrong). The page shows what BM25 retrieved, what
the fine-tuned DistilBERT reader (non-generative) answered, and what Amazon Nova Lite (generative) answered, plus the
reference answer and BERTScore for the test questions. Uses the models in models/ and, unless --offline, Amazon Bedrock
(about USD 0.0001 per generative answer). If the Bedrock call fails, the saved answer is shown and marked as saved.
Runs on 127.0.0.1 only. Needs the data in data/processed, the readers in models/ and results/bertscore_cache.json.
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DOMAINS = {"squad": "A: SQuAD (Wikipedia)", "covidqa": "B: COVID-QA (COVID-19 papers)"}
CUTOFF = 60
GROUP_ORDER = ["both right", "only non-generative right", "only generative right", "both wrong"]


def norm(text: str) -> str:
    return " ".join(text.split()).lower()


def validate(body: dict) -> tuple[str, str]:
    domain, question = body.get("domain"), str(body.get("question", "")).strip()
    if domain not in DOMAINS:
        raise ValueError("domain must be squad or covidqa")
    if not 1 <= len(question) <= 500:
        raise ValueError("question must be 1-500 characters")
    return domain, question


class Showcase:
    """The demo logic with injectable parts, so it can be tested without models or AWS.

    retrievers[domain].search(question, k) -> passages with chunk_id, text, score
    readers[domain].answer(question, passages) -> object with text, score, chunk_id
    rag(domain, question, passages) -> object with answer, source_chunk_id, input_tokens, output_tokens, cost_usd (may raise)
    saved[domain][normalised question] -> the recorded outputs of the experiment for a test question
    """

    def __init__(self, retrievers, readers, rag, saved, samples, offline=False):
        self.retrievers, self.readers, self.rag, self.saved, self.samples, self.offline = retrievers, readers, rag, saved, samples, offline
        self._reader_lock = threading.Lock()      # one model call at a time on the GPU

    def ask(self, domain: str, question: str, saved_only: bool = False) -> dict:
        known = self.saved[domain].get(norm(question))
        passages = self.retrievers[domain].search(question, k=5)
        gold = set(known["gold_chunk_ids"]) if known else set()
        out = {"domain": domain, "question": question, "known": bool(known),
               "passages": [{"chunk_id": p.chunk_id, "text": p.text, "score": round(float(p.score), 2), "is_gold": p.chunk_id in gold} for p in passages]}
        if known:
            out.update(reference=known["reference"], group=known["group"], bertscore=known["bertscore"],
                       gold_retrieved=any(p.chunk_id in gold for p in passages))

        t0 = time.perf_counter()
        with self._reader_lock:
            r = self.readers[domain].answer(question, passages)
        out["non_generative"] = {"answer": r.text, "confidence": round(float(r.score), 2), "chunk_id": r.chunk_id,
                                 "ms": round(1000 * (time.perf_counter() - t0))}

        out["generative"] = self._generative(domain, question, passages, known, saved_only or self.offline)
        return out

    def _generative(self, domain, question, passages, known, saved_only: bool) -> dict:
        def saved_answer(note):
            row = known["generative"]
            return {"answer": row["pred"], "chunk_id": row.get("source_chunk_id"), "mode": note}

        if self.rag is None and self.offline == "readers-only":
            return {"answer": None, "mode": "error", "error": "not available here: the generative answer needs Amazon Bedrock (readers-only mode)"}
        if saved_only:
            if not known:
                return {"answer": None, "mode": "error", "error": "offline: the generative system needs the internet for new questions"}
            return saved_answer("saved answer from the experiment")
        t0 = time.perf_counter()
        try:
            g = self.rag(domain, question, passages)
        except Exception as e:  # noqa: BLE001 - a live demo must not crash: fall back to the saved answer or show the error
            if known:
                return saved_answer(f"saved answer (the live call failed: {type(e).__name__})")
            return {"answer": None, "mode": "error", "error": f"the live call failed ({type(e).__name__})"}
        return {"answer": g.answer, "chunk_id": g.source_chunk_id, "mode": "live", "ms": round(1000 * (time.perf_counter() - t0)),
                "tokens": g.input_tokens + g.output_tokens, "cost_usd": round(g.cost_usd, 6)}


def make_handler(app: Showcase, page: str):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                html = page.replace("__DOMAINS__", json.dumps(DOMAINS)).replace("__OFFLINE__", json.dumps(app.offline))
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/samples":
                self._send(200, json.dumps({"groups": list(next(iter(app.samples.values()))) if app.offline == "readers-only" else GROUP_ORDER, "samples": app.samples}).encode("utf-8"), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, b"not found", "text/plain")
            try:
                length = min(int(self.headers.get("Content-Length", 0)), 4096)
                body = json.loads(self.rfile.read(length) or b"{}")
                domain, question = validate(body)
                result = app.ask(domain, question, bool(body.get("saved_only")))
                self._send(200, json.dumps(result).encode("utf-8"), "application/json")
            except (ValueError, json.JSONDecodeError) as e:
                self._send(400, json.dumps({"error": str(e)}).encode("utf-8"), "application/json")

        def log_message(self, fmt, *args):  # questions are not logged
            pass

    return Handler


def build_real(args) -> Showcase:
    """Load the real data, readers and saved results (needs the project's models and data)."""
    from rds.data.io import by_split, load_domain
    from rds.evaluation.assignment import bertscores, load_predictions, sort_into_groups
    from rds.generative.bedrock_rag import BedrockRAG
    from rds.generative.prompts import select_examples
    from rds.reader.extractive import LocalReader
    from rds.retrieval.bm25 import BM25Retriever

    setup = {"squad": [("exp1", "extractive", "squad"), ("exp1", "rag", "squad")],
             "covidqa": [("exp2", "extractive", "covidqa"), ("exp2", "rag", "covidqa")]}
    retrievers, readers, rags, saved, samples = {}, {}, {}, {}, {}
    rng = random.Random(42)
    for d, title in DOMAINS.items():
        print(f"loading {title} ...", flush=True)
        docs, chunks, qs = load_domain("data/processed", d)
        retrievers[d] = BM25Retriever(by_split(chunks, "test"))
        readers[d] = LocalReader(f"models/reader-{d}")
        if not args.offline and not args.readers_only:
            rags[d] = BedrockRAG(retrievers[d], select_examples(qs, {x["doc_id"]: x["text"] for x in docs}), region=args.region)
        gold = {q["qid"]: q["gold_chunk_ids"] for q in by_split(qs, "test")}
        if args.readers_only:
            rid = f"{setup[d][0][0]}__extractive__train-{setup[d][0][2]}__test-{d}__bm25"
            rows = load_predictions("results/bm25/predictions", rid)
            saved[d] = {norm(a["question"]): {"reference": a["golds"][0].strip(), "gold_chunk_ids": gold[a["qid"]], "group": "test questions",
                                              "bertscore": None, "non_generative": a, "generative": None} for a in rows}
            samples[d] = {"test questions": [{"question": rows[i]["question"]} for i in sorted(rng.sample(range(len(rows)), 6))]}
            continue
        runs = []
        for exp, system, train in setup[d]:
            rid = f"{exp}__{system}__train-{train}__test-{d}__bm25"
            rows = load_predictions("results/bm25/predictions", rid)
            runs.append((rows, bertscores(rows, rid)))
        (rn, bn), (rg, bg) = runs
        labels = sort_into_groups(bn, bg, CUTOFF)
        saved[d] = {norm(a["question"]): {"reference": a["golds"][0].strip(), "gold_chunk_ids": gold[a["qid"]], "group": labels[i],
                                          "bertscore": {"non_generative": round(bn[i]), "generative": round(bg[i])},
                                          "non_generative": a, "generative": b} for i, (a, b) in enumerate(zip(rn, rg))}
        samples[d] = {g: [{"question": rn[i]["question"]} for i in sorted(rng.sample([k for k, x in enumerate(labels) if x == g], 3))]
                      for g in GROUP_ORDER}

    def rag(domain, question, passages):
        return rags[domain].generate(question, passages)

    if args.readers_only:
        return Showcase(retrievers, readers, None, saved, samples, "readers-only")
    return Showcase(retrievers, readers, None if args.offline else rag, saved, samples, args.offline)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--offline", action="store_true", help="never call Bedrock; show saved generative answers for test questions")
    p.add_argument("--readers-only", action="store_true", help="no Bedrock and no generative files: BM25 passages and the non-generative reader only")
    args = p.parse_args()
    page = Path(__file__).with_name("showcase_demo.html").read_text(encoding="utf-8")
    app = build_real(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app, page))
    print(f"Showcase demo: http://127.0.0.1:{args.port}   (Ctrl+C to stop)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
