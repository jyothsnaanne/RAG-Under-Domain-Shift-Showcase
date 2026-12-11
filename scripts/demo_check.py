"""B9 demo check: call the deployed API, compare its RAG answers with the saved evaluation, save transcripts.

  python scripts/demo_check.py --stack-outputs logs/stack-outputs.json

The API key is read from API Gateway in memory and is never printed or written to a file.
Writes docs/demo/api_rag_vs_evaluation.json and docs/demo/api_agent_transcript.json.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import boto3

from rds.evaluation.metrics import normalize

KB_RAG = "results/kb/predictions/exp1__rag__train-squad__test-{}__bedrock_kb.jsonl"
COLLECTION = {"squad": "wikipedia", "covidqa": "medical"}


def ask(url: str, key: str, system: str, question: str, collection: str) -> tuple[int, dict, float]:
    req = urllib.request.Request(url, data=json.dumps({"question": question, "collection": collection, "system": system}).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": key})
    t0 = time.time()
    try:
        return 200, json.loads(urllib.request.urlopen(req, timeout=90).read()), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.time() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stack-outputs", default="logs/stack-outputs.json")
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--n", type=int, default=5, help="questions per domain")
    p.add_argument("--out-dir", default="docs/demo")
    a = p.parse_args()

    out = json.loads(Path(a.stack_outputs).read_text(encoding="utf-8"))["RagDomainShift"]
    key = boto3.client("apigateway", region_name=a.region).get_api_key(apiKey=out["ApiKeyId"], includeValue=True)["value"]
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)

    rag_rows, agent_rows = [], []
    for domain, coll in COLLECTION.items():
        saved = [json.loads(line) for line in Path(KB_RAG.format(domain)).read_text(encoding="utf-8").splitlines()][: a.n]
        for r in saved:
            status, body, secs = ask(out["ApiUrl"], key, "rag", r["question"], coll)
            same = normalize(body.get("answer", "")) == normalize(r["pred"])
            rag_rows.append({"domain": domain, "question": r["question"], "evaluation_answer": r["pred"],
                             "api_answer": body.get("answer"), "same": same, "http": status, "seconds": round(secs, 1)})
            time.sleep(1)  # the API allows 2 requests per second
        for r in saved[:3]:
            status, body, secs = ask(out["ApiUrl"], key, "agent", r["question"], coll)
            agent_rows.append({"domain": domain, "question": r["question"], "answer": body.get("answer"),
                               "chunk_id": body.get("chunk_id"), "grounded": body.get("grounded"),
                               "tool_calls": body.get("tool_calls"), "tool_limit_hit": body.get("tool_limit_hit"),
                               "cost_usd": body.get("cost_usd"), "http": status, "seconds": round(secs, 1)})
            time.sleep(1)

    (Path(a.out_dir) / "api_rag_vs_evaluation.json").write_text(json.dumps(rag_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (Path(a.out_dir) / "api_agent_transcript.json").write_text(json.dumps(agent_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    same = sum(r["same"] for r in rag_rows)
    print(f"RAG via API vs saved evaluation answers: {same} of {len(rag_rows)} identical (after normalisation)")
    for r in rag_rows:
        if not r["same"]:
            print("  differs:", r["domain"], "| eval:", str(r["evaluation_answer"])[:50].encode("ascii", "replace").decode(),
                  "| api:", str(r["api_answer"])[:50].encode("ascii", "replace").decode())
    print(f"agent via API: {sum(r['http'] == 200 for r in agent_rows)} of {len(agent_rows)} HTTP 200, "
          f"{sum(bool(r['grounded']) for r in agent_rows)} grounded, {sum(bool(r['tool_limit_hit']) for r in agent_rows)} hit the cap")


if __name__ == "__main__":
    main()
