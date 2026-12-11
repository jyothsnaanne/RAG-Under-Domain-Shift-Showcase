"""B8: significance tests and error analysis on the saved predictions (local, no AWS calls).

  python scripts/analyze_results.py            # writes results/analysis.md and results/error_examples.md

Per-question scores: token F1 and BERTScore F1 (0-100). Intervals are 95% percentile bootstrap, 10,000
resamples of questions, seed 42. Differences whose interval excludes 0 are marked as significant; there is no
correction for the number of comparisons, so treat borderline ones with care.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from rds.evaluation.analysis import CATEGORIES, categorize, mean_ci, paired_bootstrap, unpaired_bootstrap
from rds.evaluation.metrics import bertscore_f1, token_f1

RETRIEVERS = {"bm25": "results/bm25/predictions", "bedrock_kb": "results/kb/predictions"}
NAMES = {"bm25": "BM25", "bedrock_kb": "Knowledge Base"}


def load(pred_dir: Path, run_id: str) -> list[dict]:
    path = pred_dir / f"{run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    preds, golds = [r["pred"] for r in rows], [r["golds"] for r in rows]
    for r, f1, bs in zip(rows, (token_f1(p, g) for p, g in zip(preds, golds)), bertscore_f1(preds, golds)):
        r["f1"], r["bert"] = f1, 100 * bs
    return rows


def rid(exp, system, train, test, retr):
    return f"{exp}__{system}__train-{train}__test-{test}__{retr}"


def fmt(r: dict, scale: float = 1.0) -> str:
    return f"{scale * r['diff']:+.1f} [{scale * r['lo']:+.1f}, {scale * r['hi']:+.1f}]" + (" *" if r["significant"] else "")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="results/analysis.md")
    a.add_argument("--examples", default="results/error_examples.md")
    args = a.parse_args()

    runs: dict[str, list[dict]] = {}
    for retr, d in RETRIEVERS.items():
        for exp, system, train, test in [
            ("exp1", "extractive", "squad", "squad"), ("exp1", "extractive", "squad", "covidqa"),
            ("exp1", "rag", "squad", "squad"), ("exp1", "rag", "squad", "covidqa"),
            ("exp2", "extractive", "covidqa", "covidqa"), ("exp2", "extractive", "squad+covidqa", "covidqa"),
            ("exp2", "rag", "squad", "covidqa"), ("exp2", "rag", "covidqa", "covidqa"),
            ("exp1", "agent", "squad", "squad"), ("exp1", "agent", "squad", "covidqa"),
        ]:
            runs[rid(exp, system, train, test, retr)] = load(Path(d), rid(exp, system, train, test, retr))
    sc = lambda run, key: [r[key] for r in runs[run]]

    out = ["# B8 analysis: significance and errors\n",
           ("Per-question scores on the saved predictions (BERTScore F1 and token F1, 0-100). 95% percentile-bootstrap "
           "intervals, 10,000 resamples of questions, seed 42. `*` = the interval excludes 0. No correction for "
           "multiple comparisons.\n")]

    # --- A. means with intervals
    out += ["## A. Scores with 95% intervals (BERTScore F1)\n", "| Run | BERTScore F1 [95% CI] | token F1 [95% CI] |", "|---|---|---|"]
    for run in runs:
        b, f = mean_ci(sc(run, "bert")), mean_ci([100 * x for x in sc(run, "f1")])
        out.append(f"| `{run}` | {b['mean']:.1f} [{b['lo']:.1f}, {b['hi']:.1f}] | {f['mean']:.1f} [{f['lo']:.1f}, {f['hi']:.1f}] |")

    # --- B. comparisons
    out += ["\n## B. Differences (A - B), BERTScore and token F1 points\n",
            "| Comparison | Retriever | BERTScore diff [CI] | token-F1 diff [CI] |", "|---|---|---|---|"]
    for retr in RETRIEVERS:
        N = NAMES[retr]
        comps = []
        for system in ("extractive", "rag", "agent"):  # domain shift: different questions -> unpaired
            comps.append((f"{system}: SQuAD test - COVID-QA test (Exp 1 domain drop)", "unpaired",
                          rid("exp1", system, "squad", "squad", retr), rid("exp1", system, "squad", "covidqa", retr)))
        for test in ("squad", "covidqa"):  # same questions -> paired
            comps.append((f"{test} test: RAG - extractive (trained on SQuAD)", "paired",
                          rid("exp1", "rag", "squad", test, retr), rid("exp1", "extractive", "squad", test, retr)))
            comps.append((f"{test} test: agent - RAG", "paired",
                          rid("exp1", "agent", "squad", test, retr), rid("exp1", "rag", "squad", test, retr)))
            comps.append((f"{test} test: agent - extractive", "paired",
                          rid("exp1", "agent", "squad", test, retr), rid("exp1", "extractive", "squad", test, retr)))
        comps += [
            ("COVID-QA test, extractive: SQuAD then COVID-QA - SQuAD only", "paired",
             rid("exp2", "extractive", "squad+covidqa", "covidqa", retr), rid("exp1", "extractive", "squad", "covidqa", retr)),
            ("COVID-QA test, extractive: COVID-QA only - SQuAD only", "paired",
             rid("exp2", "extractive", "covidqa", "covidqa", retr), rid("exp1", "extractive", "squad", "covidqa", retr)),
            ("COVID-QA test, RAG: COVID-QA examples - SQuAD examples", "paired",
             rid("exp2", "rag", "covidqa", "covidqa", retr), rid("exp2", "rag", "squad", "covidqa", retr)),
        ]
        for label, kind, ra, rb in comps:
            fn = paired_bootstrap if kind == "paired" else unpaired_bootstrap
            if kind == "paired":
                assert [r["qid"] for r in runs[ra]] == [r["qid"] for r in runs[rb]], (ra, rb)
            bres, fres = fn(sc(ra, "bert"), sc(rb, "bert")), fn(sc(ra, "f1"), sc(rb, "f1"))
            out.append(f"| {label} | {N} | {fmt(bres)} | {fmt(fres, 100)} |")
    out.append("\n**Retriever effect (BM25 - Knowledge Base), same questions, paired**\n")
    out += ["| System / test set | BERTScore diff [CI] | token-F1 diff [CI] |", "|---|---|---|"]
    for system in ("extractive", "rag", "agent"):
        for test in ("squad", "covidqa"):
            ra, rb = rid("exp1", system, "squad", test, "bm25"), rid("exp1", system, "squad", test, "bedrock_kb")
            assert [r["qid"] for r in runs[ra]] == [r["qid"] for r in runs[rb]]
            out.append(f"| {system} on {test} | {fmt(paired_bootstrap(sc(ra, 'bert'), sc(rb, 'bert')))} | "
                       f"{fmt(paired_bootstrap(sc(ra, 'f1'), sc(rb, 'f1')), 100)} |")

    # --- C. error categories
    out += ["\n## C. Why answers are wrong (token F1 < 0.5)\n",
            ("Each wrong answer gets one label, checked in this order: `retrieval_miss` (gold chunk not in the top 5), "
            "`abstained` (\"I don't know\"), `semantically_close` (BERTScore >= 60 although wording differs), "
            "`too_long` (more than 2x the gold length), `too_short` (less than half), `wrong_answer`.\n"),
            "| Run | wrong / n | " + " | ".join(CATEGORIES) + " |", "|---|---|" + "---|" * len(CATEGORIES)]
    cats: dict[str, dict[str, list]] = {}
    for run, rows in runs.items():
        if not run.startswith("exp1"):
            continue
        by: dict[str, list] = defaultdict(list)
        for r in rows:
            c = categorize(r, r["f1"], r["bert"])
            if c:
                by[c].append(r)
        cats[run] = by
        n_wrong, cnt = sum(len(v) for v in by.values()), Counter({k: len(v) for k, v in by.items()})
        out.append(f"| `{run}` | {n_wrong} / {len(rows)} | " + " | ".join(str(cnt[c]) for c in CATEGORIES) + " |")

    # --- D. by question type
    out += ["\n## D. By question type, Experiment 1 RAG with BM25 (BERTScore F1, n in brackets)\n"]
    types = sorted({r["qtype"] for run in runs for r in runs[run]})
    out += ["| Question type | SQuAD | COVID-QA |", "|---|---|---|"]
    for t in types:
        cells = []
        for test in ("squad", "covidqa"):
            vals = [r["bert"] for r in runs[rid("exp1", "rag", "squad", test, "bm25")] if r["qtype"] == t]
            cells.append(f"{sum(vals) / len(vals):.1f} ({len(vals)})" if vals else "-")
        out.append(f"| {t} | {cells[0]} | {cells[1]} |")
    out.append("\nSmall groups (n under about 30) are noisy.")

    # --- E. agent behaviour
    out += ["\n## E. Agent behaviour (Experiment 1)\n",
            ("The agent stops after 8 tool calls and then answers \"I don't know\" (limit hit). Its `retrieval_hit` counts "
            "every chunk it saw over all of its searches, so it is not comparable with the single-search systems.\n"),
            ("| Run | n | limit hit | abstained (any reason) | tool-call errors | gold chunk seen, among limit hits | "
            "BERTScore all | BERTScore without limit hits |"), "|---|---|---|---|---|---|---|---|"]
    for run, rows in runs.items():
        if "__agent__" not in run:
            continue
        hit = [r for r in rows if r.get("tool_limit_hit")]
        rest = [r["bert"] for r in rows if not r.get("tool_limit_hit")]
        abst = sum(r["pred"].strip().lower().startswith("i don't know") for r in rows)
        errs = sum(bool(r.get("error")) for r in rows)
        seen = sum(r["retrieval_hit"] for r in hit)
        out.append(f"| `{run}` | {len(rows)} | {len(hit)} ({100 * len(hit) / len(rows):.1f}%) | {abst} ({100 * abst / len(rows):.1f}%) | "
                   f"{errs} | {seen} of {len(hit)} | {sum(r['bert'] for r in rows) / len(rows):.1f} | "
                   f"{sum(rest) / len(rest):.1f} (n={len(rest)}) |")
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")

    # --- examples (random but reproducible)
    ex = ["# Error examples (4 per category, random, seed 42)\n"]
    rng = random.Random(42)
    for run in (rid("exp1", "rag", "squad", "covidqa", "bm25"), rid("exp1", "extractive", "squad", "covidqa", "bm25"),
                rid("exp1", "rag", "squad", "squad", "bm25")):
        ex.append(f"\n## `{run}`\n")
        for c in CATEGORIES:
            rows = cats[run].get(c, [])
            ex.append(f"\n### {c} ({len(rows)})\n")
            for r in rng.sample(rows, min(4, len(rows))):
                ex.append(f"- **Q:** {r['question'][:200]}\n  - gold: {r['golds'][0][:160]}\n  - pred: {r['pred'][:160]}\n"
                          f"  - token F1 {100 * r['f1']:.0f}, BERTScore {r['bert']:.0f}, qtype {r['qtype']}")
    Path(args.examples).write_text("\n".join(ex) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {args.examples}")


if __name__ == "__main__":
    main()
