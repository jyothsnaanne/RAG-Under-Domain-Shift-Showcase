"""U6 Experiment runner: produce predictions (cached, resumable), then score them."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from rds.evaluation.metrics import exact_match, token_f1
from rds.generative.prompts import is_abstention


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    system: str        # lexical | extractive | rag | agent
    train_domain: str  # data the reader was trained on / few-shot examples came from ("none" for lexical)
    test_domain: str
    retriever: str

    @property
    def run_id(self) -> str:
        return f"{self.experiment}__{self.system}__train-{self.train_domain}__test-{self.test_domain}__{self.retriever}"


def plan(experiments: list[str], systems: list[str], retriever: str, readers_available: set[str]) -> list[RunSpec]:
    """The experiment design from the proposal, as data."""
    runs = []
    if "exp1" in experiments:
        for test in ("squad", "covidqa"):
            if "lexical" in systems:
                runs.append(RunSpec("exp1", "lexical", "none", test, retriever))
            if "extractive" in systems and "squad" in readers_available:
                runs.append(RunSpec("exp1", "extractive", "squad", test, retriever))
            if "rag" in systems:
                runs.append(RunSpec("exp1", "rag", "squad", test, retriever))
            if "agent" in systems:
                runs.append(RunSpec("exp1", "agent", "squad", test, retriever))
    if "exp2" in experiments:
        if "extractive" in systems:
            for train in ("squad", "covidqa", "squad+covidqa"):
                if train in readers_available:
                    runs.append(RunSpec("exp2", "extractive", train, "covidqa", retriever))
        if "rag" in systems:
            for train in ("squad", "covidqa"):
                runs.append(RunSpec("exp2", "rag", train, "covidqa", retriever))
    return runs


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def predict(spec: RunSpec, questions: list[dict], answer_fn, out_dir: Path, gold_key: str = "gold_chunk_ids") -> Path:
    """answer_fn(question_dict) -> dict(pred, source_chunk_id, retrieved_ids, + optional usage fields).
    Results are appended one line per question, so an interrupted run resumes where it stopped."""
    path = out_dir / f"{spec.run_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {json.loads(l)["qid"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    with path.open("a", encoding="utf-8") as f:
        for i, q in enumerate(questions):
            if q["qid"] in done:
                continue
            r = answer_fn(q)
            retrieved = r.get("retrieved_ids", [])
            row = {"qid": q["qid"], "qtype": q["qtype"], "question": q["question"], "golds": q["answers"],
                   "pred": r["pred"], "source_chunk_id": r.get("source_chunk_id"),
                   "retrieved_ids": retrieved,
                   "retrieval_hit": bool(set(retrieved) & set(q[gold_key])),
                   **{k: r[k] for k in ("input_tokens", "output_tokens", "latency_ms", "cost_usd",
                                         "tool_calls", "searches", "guardrail_overrode",
                                         "tool_limit_hit", "error") if k in r}}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"  {spec.run_id}: {i + 1}/{len(questions)}")
    return path


def score(path: Path, use_bertscore: bool = False, error_f1_threshold: float = 0.5) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    em = [exact_match(r["pred"], r["golds"]) for r in rows]
    f1 = [token_f1(r["pred"], r["golds"]) for r in rows]
    out = {
        "n": len(rows),
        "exact_match": round(100 * mean(em), 2),
        "token_f1": round(100 * mean(f1), 2),
        "recall@5": round(100 * mean(r["retrieval_hit"] for r in rows), 2),
        "abstain_rate": round(100 * mean(is_abstention(r["pred"]) for r in rows), 2),
        "avg_pred_words": round(mean(len(r["pred"].split()) for r in rows), 1),
    }
    if use_bertscore:
        from rds.evaluation.metrics import bertscore_f1
        out["bertscore_f1"] = round(100 * mean(bertscore_f1([r["pred"] for r in rows], [r["golds"] for r in rows])), 2)
    wrong = [r for r, f in zip(rows, f1) if f < error_f1_threshold]
    out["errors"] = {
        "retrieval_miss": sum(not r["retrieval_hit"] for r in wrong),
        "answer_error": sum(r["retrieval_hit"] for r in wrong),
    }
    for k in ("cost_usd", "input_tokens", "latency_ms", "tool_calls"):
        vals = [r[k] for r in rows if k in r]
        if vals:
            out[f"avg_{k}"] = round(mean(vals), 6 if k == "cost_usd" else 1)
    if any("cost_usd" in r for r in rows):
        out["total_cost_usd"] = round(sum(r.get("cost_usd", 0) for r in rows), 4)
    return out


def summary_markdown(scores: dict[str, dict], meta: dict) -> str:
    cols = ["exact_match", "token_f1", "bertscore_f1", "recall@5", "abstain_rate", "avg_pred_words", "total_cost_usd"]
    lines = [f"# Results\n\ncommit `{meta['commit']}` · retriever `{meta['retriever']}` · model `{meta.get('model_id')}`\n",
             "| Run | n | " + " | ".join(cols) + " | retrieval miss / answer error |",
             "|---|---|" + "---|" * len(cols) + "---|"]
    for run_id, s in scores.items():
        vals = " | ".join(str(s.get(c, "—")) for c in cols)
        lines.append(f"| `{run_id}` | {s['n']} | {vals} | {s['errors']['retrieval_miss']} / {s['errors']['answer_error']} |")
    return "\n".join(lines) + "\n"
