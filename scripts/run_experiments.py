"""Run Experiments 1 and 2 and write results/summary.md.

Examples
  # offline, no AWS, no GPU (lexical baseline only) -- good smoke test
  python scripts/run_experiments.py --systems lexical

  # full study after training readers and deploying the stack
  python scripts/run_experiments.py --systems lexical,extractive,rag,agent \
      --retriever bedrock_kb --kb-id ABCDEFGHIJ --bertscore

  # cheap trial run on 50 questions per test set
  python scripts/run_experiments.py --systems rag --limit 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rds.data.io import by_split, load_domain
from rds.evaluation.runner import git_commit, plan, predict, score, summary_markdown
from rds.retrieval.bm25 import BM25Retriever

COLLECTION = {"squad": "wikipedia", "covidqa": "medical"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--experiments", default="exp1,exp2")
    p.add_argument("--systems", default="lexical,extractive,rag,agent")
    p.add_argument("--retriever", choices=["bm25", "bedrock_kb"], default="bm25")
    p.add_argument("--kb-id")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--model-id", default="us.amazon.nova-lite-v1:0")
    p.add_argument("--region", default=None)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--bertscore", action="store_true")
    p.add_argument("--out-dir", default="results")
    a = p.parse_args()

    data = {d: load_domain(a.processed_dir, d) for d in ("squad", "covidqa")}
    readers = {name.replace("reader-", "").replace("_", "+") for name in
               (x.name for x in Path(a.models_dir).glob("reader-*") if (x / "config.json").exists())}
    specs = plan(a.experiments.split(","), a.systems.split(","), a.retriever, readers)
    print(f"{len(specs)} runs planned; trained readers found: {sorted(readers) or 'none'}")

    retrievers: dict[str, object] = {}

    def retriever_for(domain):
        if domain not in retrievers:
            if a.retriever == "bm25":
                retrievers[domain] = BM25Retriever(by_split(data[domain][1], "test"))
            else:
                from rds.retrieval.bedrock_kb import BedrockKBRetriever
                retrievers[domain] = BedrockKBRetriever(a.kb_id, domain, region=a.region)
        return retrievers[domain]

    def answer_fn_for(spec):
        ret = retriever_for(spec.test_domain)
        if spec.system in ("lexical", "extractive"):
            if spec.system == "lexical":
                from rds.reader.lexical import LexicalSentenceReader
                reader = LexicalSentenceReader()
            else:
                from rds.reader.extractive import LocalReader
                reader = LocalReader(str(Path(a.models_dir) / f"reader-{spec.train_domain.replace('+', '_')}"))

            def fn(q):
                passages = ret.search(q["question"], k=a.k)
                r = reader.answer(q["question"], passages)
                return {"pred": r.text, "source_chunk_id": r.chunk_id, "retrieved_ids": [x.chunk_id for x in passages]}
            return fn
        if spec.system == "rag":
            from rds.generative.bedrock_rag import BedrockRAG
            from rds.generative.prompts import select_examples
            docs, _, qs = data[spec.train_domain]
            examples = select_examples(qs, {d["doc_id"]: d["text"] for d in docs})
            rag = BedrockRAG(ret, examples, model_id=a.model_id, k=a.k, region=a.region)

            def fn(q):
                r = rag.answer(q["question"])
                return {"pred": r.answer, "source_chunk_id": r.source_chunk_id,
                        "retrieved_ids": [x.chunk_id for x in r.passages], "input_tokens": r.input_tokens,
                        "output_tokens": r.output_tokens, "latency_ms": r.latency_ms, "cost_usd": r.cost_usd}
            return fn
        if spec.system == "agent":
            from rds.agent.qa_agent import QAAgent
            from rds.agent.tools import QAToolbox
            reader = None
            if "squad" in readers:
                from rds.reader.extractive import LocalReader
                reader = LocalReader(str(Path(a.models_dir) / "reader-squad"))
            box = QAToolbox(retrievers={COLLECTION[spec.test_domain]: ret}, reader=reader, k=a.k)
            agent = QAAgent(box, model_id=a.model_id, region=a.region)

            def fn(q):
                r = agent.answer(q["question"], COLLECTION[spec.test_domain])
                seen = [c for t in r["trace"] if t["tool"] == "search" for c in t["chunk_ids"]]
                return {"pred": r["answer"], "source_chunk_id": r["chunk_id"], "retrieved_ids": seen,
                        **{k: r[k] for k in ("input_tokens", "output_tokens", "latency_ms", "cost_usd",
                                             "tool_calls", "searches", "guardrail_overrode", "tool_limit_hit",
                                             "error")}}
            return fn
        raise ValueError(spec.system)

    out = Path(a.out_dir)
    scores = {}
    for spec in specs:
        test_q = by_split(data[spec.test_domain][2], "test")[: a.limit]
        print(f"-> {spec.run_id} ({len(test_q)} questions)")
        path = predict(spec, test_q, answer_fn_for(spec), out / "predictions")
        scores[spec.run_id] = score(path, use_bertscore=a.bertscore)
    meta = {"commit": git_commit(), "retriever": a.retriever, "model_id": a.model_id, "k": a.k, "limit": a.limit}
    (out / "scores.json").write_text(json.dumps({"meta": meta, "scores": scores}, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(scores, meta), encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
