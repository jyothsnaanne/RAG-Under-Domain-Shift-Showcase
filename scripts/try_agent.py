"""Try the QA agent on your computer and watch what it does, step by step.

Search is local BM25 over the test chunks (no Knowledge Base needed); the agent model is Nova Lite on Bedrock,
so each question costs about USD 0.001 and needs AWS credentials with Bedrock access (default Region us-east-2).

  python scripts/try_agent.py                                         # two sample questions, one per domain
  python scripts/try_agent.py "How many nucleotides does bovine coronavirus contain?" --collection medical
  python scripts/try_agent.py "Who was the first emperor of the Qin dynasty?" --collection wikipedia
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from rds.agent.qa_agent import QAAgent
from rds.agent.tools import QAToolbox
from rds.data.io import by_split, load_domain
from rds.retrieval.bm25 import BM25Retriever

DOMAIN = {"wikipedia": "squad", "medical": "covidqa"}
SAMPLES = [("What has to accounted for that causes no net force being the cause of constant velocity motion?", "wikipedia"),
           ("How many nucleotides does bovine coronavirus contain?", "medical")]


def ascii_safe(text: str) -> str:
    return text.encode("ascii", "replace").decode()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?", help="your question (omit to run two samples)")
    p.add_argument("--collection", choices=list(DOMAIN), default="medical")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--model-id", default="us.amazon.nova-lite-v1:0")
    p.add_argument("--region", default=os.environ.get("AWS_DEFAULT_REGION", "us-east-2"))
    p.add_argument("--no-reader", action="store_true", help="skip the fine-tuned reader tool (faster start)")
    a = p.parse_args()

    retrievers = {c: BM25Retriever(by_split(load_domain(a.processed_dir, d)[1], "test")) for c, d in DOMAIN.items()}
    reader = None
    if not a.no_reader and Path("models/reader-squad/config.json").exists():
        from rds.reader.extractive import LocalReader
        reader = LocalReader("models/reader-squad")
    box = QAToolbox(retrievers=retrievers, reader=reader)
    agent = QAAgent(box, model_id=a.model_id, region=a.region)

    for question, collection in ([(a.question, a.collection)] if a.question else SAMPLES):
        print(f"\nQUESTION ({collection}): {ascii_safe(question)}")
        t0 = time.time()
        r = agent.answer(question, collection)
        for i, step in enumerate(r["trace"], 1):
            if step["tool"] == "search":
                print(f"  {i}. search_documents  query={ascii_safe(step['query'])!r}  -> {len(step['chunk_ids'])} passages, top: {step['chunk_ids'][0]}")
            elif step["tool"] == "extract":
                print(f"  {i}. extract_answer_span  reader says {ascii_safe(step['answer'])!r} (confidence {step['score']:.2f})")
            elif step["tool"] == "check":
                print(f"  {i}. check_grounding  {step['chunk_id']}  -> {step['verdict']} ({step['score']:.0%} of the answer's words are in the passage)")
            else:
                print(f"  {i}. {step['tool']}")
        print(f"ANSWER: {ascii_safe(r['answer'])}")
        cited = box.seen.get(r["chunk_id"] or "")
        if cited:
            print(f"  from {r['chunk_id']}: {ascii_safe(cited.text[:220])}...")
        flags = [f for f, on in (("hit the 8-call limit", r["tool_limit_hit"]), ("guardrail replaced the answer", r["guardrail_overrode"]),
                                 (f"error: {r['error']}", r["error"])) if on]
        print(f"  grounded={r['grounded']}  tool calls={r['tool_calls']}  {time.time() - t0:.1f}s  cost=${r['cost_usd']:.5f}  {'; '.join(flags)}")


if __name__ == "__main__":
    main()
