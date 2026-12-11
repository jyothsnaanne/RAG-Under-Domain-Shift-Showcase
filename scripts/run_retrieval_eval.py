"""Bolt B2: measure retrieval recall@k on each domain's test collection.

Usage:
  python scripts/run_retrieval_eval.py --retriever bm25
  python scripts/run_retrieval_eval.py --retriever bedrock_kb --kb-id XXXXXXXX
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from rds.data.io import by_split, load_domain
from rds.retrieval.base import recall_at_k
from rds.retrieval.bm25 import BM25Retriever


def make_retriever(name: str, chunks: list[dict], domain: str, kb_id: str | None):
    if name == "bm25":
        return BM25Retriever(chunks)
    from rds.retrieval.bedrock_kb import BedrockKBRetriever
    return BedrockKBRetriever(kb_id, domain)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--retriever", choices=["bm25", "bedrock_kb"], default="bm25")
    p.add_argument("--kb-id")
    p.add_argument("--ks", default="1,5,10")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    ks = [int(k) for k in a.ks.split(",")]
    results = {}
    for domain in ("squad", "covidqa"):
        _, chunks, questions = load_domain(a.processed_dir, domain)
        test_chunks, test_q = by_split(chunks, "test"), by_split(questions, "test")
        t0 = time.time()
        r = make_retriever(a.retriever, test_chunks, domain, a.kb_id)
        hits, by_type = defaultdict(int), defaultdict(lambda: [0, 0])
        for q in test_q:
            passages = r.search(q["question"], k=max(ks))
            for k in ks:
                hits[k] += recall_at_k(passages[:k], q["gold_chunk_ids"])
            by_type[q["qtype"]][0] += recall_at_k(passages[:5], q["gold_chunk_ids"])
            by_type[q["qtype"]][1] += 1
        results[domain] = {
            "retriever": a.retriever,
            "collection_chunks": len(test_chunks),
            "questions": len(test_q),
            **{f"recall@{k}": round(hits[k] / len(test_q), 4) for k in ks},
            "recall@5_by_qtype": {t: round(h / n, 3) for t, (h, n) in sorted(by_type.items())},
            "seconds": round(time.time() - t0, 1),
        }
    print(json.dumps(results, indent=2))
    out = Path(a.out or f"results/retrieval_{a.retriever}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
