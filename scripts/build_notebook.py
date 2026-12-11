"""Build and run notebooks/final_project.ipynb (the CMSC 516 final-project notebook).

  python scripts/build_notebook.py              # write the notebook, run it end to end, save the outputs inside it
  python scripts/build_notebook.py --no-run     # write it without running

The notebook reads the saved predictions in results/ and the BERTScore cache (scripts/cache_bertscores.py), so it runs
in well under a minute with no AWS access. Needs nbformat, nbclient and ipykernel.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import nbformat as nbf

OUT = Path("notebooks/final_project.ipynb")
CELLS: list = []


def md(text: str) -> None:
    CELLS.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r'''
# Question answering from Wikipedia to COVID-19 papers
**CMSC 516 final project, Fall 2026**  ·  Author: Jyothsna Anne

**Task.** Question answering: given a question and a collection of documents, find the passage that matters and return the short answer.
The same task is run in two domains. **Domain A:** SQuAD v1.1 (Wikipedia paragraphs, general text). **Domain B:** COVID-QA (questions about
COVID-19 research papers, specialist text).

**Two systems, built the same way in both domains** (only the data changes):

| | Non-generative | Generative |
|---|---|---|
| Retrieval | BM25, top 5 chunks of the domain's own documents | the same BM25 top 5 chunks |
| Answering | DistilBERT fine-tuned on the domain's training questions; returns an answer **span** from the chunks | Amazon Nova Lite (Bedrock) prompted with the chunks and 3 labelled examples from the domain's training set |

**Evaluation.** Each system is trained or prompted on a domain's training set and tested on that domain's test questions, and both systems
answer exactly the same test questions. The main metric is BERTScore F1 against the reference answer (the metric the assignment names for QA),
because the generative system can word a right answer differently from the reference; exact match and token F1 are extra columns.
Means come with 95% bootstrap intervals, and every test question is sorted into four groups (both right, only one system right, both wrong)
for the error analysis.

**Why domain B should be harder.** A COVID-QA document is a whole research paper, not one paragraph, so retrieval has to find the right
passage in much more text. The vocabulary is technical, so a model pre-trained and fine-tuned on general text has seen less of it. There are
far fewer labelled training questions. And the reference answers are longer, often whole sentences, so where the right answer starts and ends
is less clear. Sections 1 and 2 measure these differences from the data.

**Biggest risk.** The small COVID-QA training set: with few labelled questions the fine-tuned reader may not learn the domain, and then a low
domain-B score would say more about too little training data than about the domain itself. A second risk is the metric: BERTScore can score a
wrong answer high when it looks like the right one (a different number or name), so section 6 looks for those cases.

This notebook runs end to end from the saved model outputs in `results/` (no AWS access needed). Set `LIVE = True` in the first
code cell to re-run the models instead.
''')

code(r'''
import os, sys, json, re, subprocess
from collections import Counter
from pathlib import Path

ROOT = Path.cwd().resolve()
while not (ROOT / "src" / "rds").exists():     # find the project folder whatever the notebook's working directory is
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

pd.set_option("display.max_colwidth", 140)
pd.set_option("display.width", 220)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

LIVE = False                    # True: re-run the readers and Nova Lite (needs models/ and AWS credentials). False: saved outputs.
CUTOFF = 60                     # BERTScore at or above this counts as a right answer (explained in section 6)
PRED = {"bm25": "results/bm25/predictions", "bedrock_kb": "results/kb/predictions"}
DOMAINS = ["squad", "covidqa"]
LABEL = {"squad": "A: SQuAD (Wikipedia)", "covidqa": "B: COVID-QA (COVID-19 papers)"}
print("project folder:", ROOT.name)
''')

md(r'''
## 1. The task and the two domains
Both datasets are public and have a reference answer for every question. Domain A is general text; domain B is specialist text.
''')

code(r'''
if not all(Path(f"data/processed/{d}").exists() for d in DOMAINS):      # one-time download of the public data (about 80 MB)
    subprocess.run([sys.executable, "-m", "rds.data.etl"], check=True, env={**os.environ, "PYTHONPATH": "src"})

from rds.data.io import by_split, load_domain
DATA = {d: load_domain("data/processed", d) for d in DOMAINS}          # documents, chunks, questions

from rds.data.etl import COVIDQA_TEST_FRACTION, SEED

def words(texts):
    return float(np.mean([len(t.split()) for t in texts]))

counts = []                                                             # questions and documents in each set, counted from the data files
for d in DOMAINS:
    docs, chunks, qs = DATA[d]
    for split, name in (("train", "training"), ("test", "test")):
        counts.append({"domain": LABEL[d], "set": name, "questions": len(by_split(qs, split)),
                       "documents": len(by_split(docs, split)), "chunks": len(by_split(chunks, split))})
display(Markdown("**Questions and documents per set**"))
display(pd.DataFrame(counts).set_index(["domain", "set"]))

text_stats = pd.DataFrame([{"domain": LABEL[d], "avg words per document": round(words([x["text"] for x in DATA[d][0]])),
                            "avg words per answer (test)": round(words([q["answers"][0] for q in by_split(DATA[d][2], "test")]), 1)}
                           for d in DOMAINS]).set_index("domain")
display(Markdown("**Length of the text and of the answers**"))
display(text_stats)

sq_docs, _, sq_qs = DATA["squad"]
cq_docs, _, cq_qs = DATA["covidqa"]
dev_total = len(by_split(sq_qs, "test")) + len(by_split(sq_qs, "dev"))
shared = {q["doc_id"] for q in by_split(cq_qs, "train")} & {q["doc_id"] for q in by_split(cq_qs, "test")}
print(f"SQuAD test set: {len(by_split(sq_qs, 'test'))} questions drawn from the {dev_total:,}-question dev set, stratified by question type "
      f"(seed {SEED}); its collection is every dev-set paragraph ({len(by_split(sq_docs, 'test')):,}).")
print(f"COVID-QA test set: all {len(by_split(cq_qs, 'test'))} questions on {len(by_split(cq_docs, 'test'))} of the {len(cq_docs)} papers "
      f"({1 - COVIDQA_TEST_FRACTION:.0%}/{COVIDQA_TEST_FRACTION:.0%} split by paper, seed {SEED}); papers in both sets: {len(shared)}.")
''')

code(r'''
for d in DOMAINS:                                                       # one test question from each dataset, read from the data files
    docs, _, qs = DATA[d]
    q = by_split(qs, "test")[0]
    text = {x["doc_id"]: x["text"] for x in docs}[q["doc_id"]]
    s = q["answer_starts"][0]
    print(f"[{LABEL[d]}]\n  question : {q['question']}\n  reference: {q['answers'][0].strip()}\n  context  : ...{text[max(0, s - 160): s + 200].strip()}...\n")
''')

md(r'''
## 2. Why domain B should be harder
Facts from the data (the reasons are in the introduction). Two kinds of difference matter here: the **text** (short Wikipedia paragraphs
vs. long specialist papers, so retrieval has much more to sort through) and the **answers** (see *avg words per answer* in section 1).
The next cell measures how much of domain B's vocabulary the models could have seen in each domain's training text.
''')

code(r'''
tok = lambda t: re.findall(r"[a-z]+", t.lower())
train_text = {d: [x["text"] for x in by_split(DATA[d][0], "train")] for d in DOMAINS}
test_text = {d: [x["text"] for x in by_split(DATA[d][0], "test")] for d in DOMAINS}
vocab = {d: {w for t in train_text[d] for w in tok(t)} for d in DOMAINS}

def unseen(test_domain, train_domain):
    toks = [w for t in test_text[test_domain] for w in tok(t)]
    types = set(toks)
    return 100 * len(types - vocab[train_domain]) / len(types), 100 * sum(w not in vocab[train_domain] for w in toks) / len(toks)

rows = []
for test_d, train_d in [("squad", "squad"), ("covidqa", "covidqa"), ("covidqa", "squad"), ("squad", "covidqa")]:
    t, k = unseen(test_d, train_d)
    rows.append({"test text": LABEL[test_d], "vocabulary from the training text of": LABEL[train_d],
                 "% of word types never seen": round(t, 1), "% of running words never seen": round(k, 1)})
VOCAB = pd.DataFrame(rows)
display(VOCAB)
''')

md(r'''
## 3. The two systems
**Retrieval (shared).** Each domain has its own document collection, cut into chunks of 200 words with 50 words of overlap (BM25 over the
*test* documents of that domain). Both systems receive the same top 5 chunks, so differences come from how the answer is produced.

**Non-generative.** `distilbert-base-uncased` fine-tuned for extractive QA on the domain's training questions (it picks a start and end
position inside the retrieved chunks; it never writes new text). One reader is trained on SQuAD, a second reader of the same kind on COVID-QA.

**Generative.** Amazon Nova Lite (via the Bedrock Converse API, temperature 0) gets the question, the 5 chunks and three labelled examples
**from the training split of the domain being tested**, and answers with the shortest phrase it can copy, or "I don't know".
The cells below show exactly what each system is given.
''')

code(r'''
print("Reader training settings (same script and learning rate; only the data and the epoch count differ):")
for d in DOMAINS:
    p = Path(f"models/reader-{d}/training_config.json")
    if p.exists():
        c = json.loads(p.read_text(encoding="utf-8"))
        print(f"  {LABEL[d]:32s} train questions {c['train_questions']:>6,}  windows {c['train_windows']:>6,}  epochs {c['epochs']}  lr {c['lr']}  batch {c['batch_size']}  base model {c['base_model']}")
    else:
        print(f"  {LABEL[d]:32s} (trained model not in this copy of the project)")

from rds.generative.prompts import SYSTEM_PROMPT, PROMPT_VERSION, select_examples
EXAMPLES = {d: select_examples(DATA[d][2], {x["doc_id"]: x["text"] for x in DATA[d][0]}) for d in DOMAINS}   # TRAIN split only
print(f"\nGenerative system prompt (version {PROMPT_VERSION}):\n{SYSTEM_PROMPT}")
for d in DOMAINS:
    print(f"\nThree few-shot examples used when testing on {LABEL[d]} (drawn from its training questions):")
    for e in EXAMPLES[d]:
        print(f"  Q: {e['question']}\n  A: {e['answer']}")
''')

md(r'''
**A difference I want to be upfront about.** The SQuAD reader was trained for 2 epochs and the COVID-QA reader for 4, because COVID-QA has only
1,480 training questions. The assignment asks for the same design in both domains with only the data changing, so this is a deviation. I did not
test whether 2 epochs would change the COVID-QA result.
''')

code(r'''
def live_demo(domain, question):
    """Re-run both systems on one question (needs models/ and AWS credentials). Only used when LIVE = True."""
    from rds.retrieval.bm25 import BM25Retriever
    from rds.reader.extractive import LocalReader
    from rds.generative.bedrock_rag import BedrockRAG
    retriever = BM25Retriever(by_split(DATA[domain][1], "test"))
    passages = retriever.search(question, k=5)
    reader = LocalReader(f"models/reader-{domain}")
    rag = BedrockRAG(retriever, EXAMPLES[domain], region="us-east-2")
    return {"non-generative": reader.answer(question, passages).text, "generative": rag.generate(question, passages).answer}

if LIVE:
    for d in DOMAINS:
        q = by_split(DATA[d][2], "test")[0]["question"]
        print(LABEL[d], "|", q, "|", live_demo(d, q))
else:
    print("LIVE = False: using the saved outputs of the same systems (results/bm25/predictions/).")
''')

md(r'''
## 4. Evaluation
**Metric: BERTScore F1** (roberta-large, rescaled so that 0 is a typical unrelated pair and 100 is identical). The generative system often answers with a phrase
or sentence while the reference is a short span, so exact match would punish it for wording; BERTScore compares meaning. Its weakness is the opposite
case: a wrong answer that *looks like* the right one (a wrong number or name) can score high. Section 6 looks for those. Exact match and token F1 are shown as extra
columns. Both systems are scored on the same questions, which the next cell checks.
''')

code(r'''
from rds.evaluation.analysis import mean_ci, paired_bootstrap
from rds.evaluation.assignment import (ERROR_KINDS, GROUPS, bertscores, drop_difference, error_kind, high_but_wrong,
                                       load_predictions, pick_examples, sort_into_groups)
from rds.evaluation.metrics import exact_match, token_f1

SETUP = {("non-generative", "squad"): ("exp1", "extractive", "squad"),      # trained / prompted on the tested domain
         ("generative", "squad"): ("exp1", "rag", "squad"),
         ("non-generative", "covidqa"): ("exp2", "extractive", "covidqa"),
         ("generative", "covidqa"): ("exp2", "rag", "covidqa")}

def run_id(exp, system, train, test, retr):
    return f"{exp}__{system}__train-{train}__test-{test}__{retr}"

def load_run(exp, system, train, test, retr):
    rid = run_id(exp, system, train, test, retr)
    rows = load_predictions(PRED[retr], rid)
    return rows, bertscores(rows, rid)             # per-question BERTScore from the cache

def load_main(retr):
    return {(s, d): load_run(*SETUP[(s, d)][:2], SETUP[(s, d)][2], d, retr) for (s, d) in SETUP}

MAIN = {retr: load_main(retr) for retr in PRED}
R = MAIN["bm25"]
for d in DOMAINS:
    assert [r["qid"] for r in R[("non-generative", d)][0]] == [r["qid"] for r in R[("generative", d)][0]]
    print(f"{LABEL[d]}: both systems answered the same {len(R[('generative', d)][0])} questions")
''')

md(r'''
## 5. Results: two systems, two domains
Each system is built and tested **in each domain** (trained or prompted on that domain's training data, tested on that domain's test questions).
Retrieval is BM25 for both. Brackets are 95% bootstrap intervals over the test questions.
''')

code(r'''
def fmt(values, scale=1.0):
    ci = mean_ci([scale * v for v in values])
    return f"{ci['mean']:.1f} [{ci['lo']:.1f}, {ci['hi']:.1f}]"

def results_table(runs, retriever_name):
    out, plain = [], {}
    for system, title in [("non-generative", f"Non-generative ({retriever_name} + fine-tuned DistilBERT)"),
                          ("generative", f"Generative ({retriever_name} + Nova Lite, 3-shot)")]:
        row, means = {"system": title}, []
        for d in DOMAINS:
            rows, bert = runs[(system, d)]
            row[f"{LABEL[d]}  (n={len(rows)})"] = fmt(bert)
            means.append(float(np.mean(bert)))
        row["drop A to B"] = f"{means[0] - means[1]:.1f}"
        row["drop as % of A"] = f"{100 * (means[0] - means[1]) / means[0]:.0f}%"
        out.append(row)
        plain[system] = means
    return pd.DataFrame(out).set_index("system"), plain

TABLE, MEANS = results_table(R, "BM25")
display(Markdown("**BERTScore F1 (0 to 100), BM25 retrieval**"))
display(TABLE)

extra = []
for system in ("non-generative", "generative"):
    row = {"system": system}
    for d in DOMAINS:
        rows, _ = R[(system, d)]
        row[f"EM, {d}"] = round(100 * np.mean([exact_match(r["pred"], r["golds"]) for r in rows]), 1)
        row[f"token F1, {d}"] = round(100 * np.mean([token_f1(r["pred"], r["golds"]) for r in rows]), 1)
    extra.append(row)
display(Markdown("**Extra metrics for reference (exact match and token F1)**"))
display(pd.DataFrame(extra).set_index("system"))

dd = drop_difference(R[("non-generative", "squad")][1], R[("non-generative", "covidqa")][1],
                     R[("generative", "squad")][1], R[("generative", "covidqa")][1])
print(f"\nThe non-generative system loses {dd['non_generative_drop']:.1f} points from A to B, the generative system {dd['generative_drop']:.1f}.")
print(f"Difference in drops: {dd['difference']:.1f} points, 95% interval [{dd['lo']:.1f}, {dd['hi']:.1f}] -> {'the interval excludes 0' if dd['significant'] else 'the interval includes 0'}.")

fig, ax = plt.subplots(figsize=(6.2, 3.4))
w = 0.36
for i, (system, color) in enumerate([("non-generative", "#4C78A8"), ("generative", "#F58518")]):
    bars = ax.bar(np.arange(2) + (i - 0.5) * w, MEANS[system], w, label=system, color=color)
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
ax.set_xticks(range(2), [LABEL[d] for d in DOMAINS])
ax.set_ylabel("BERTScore F1"); ax.set_ylim(0, 100); ax.legend(frameon=False); ax.set_title("Both systems lose accuracy in domain B")
plt.tight_layout(); plt.show()
''')

md(r'''
## 6. Error analysis
### 6.1 The four groups and the cutoff
BERTScore is a score, not right or wrong, so I need a cutoff: **an answer counts as right if its BERTScore is at least 60.** I chose 60 by comparing against a
plain word-overlap check (token F1 of at least 0.5): at 60 the two agree on about 90% of answers or more, and answers under 60 are clearly not the reference.
The weakness is that some wrong answers still score 60 or more; section 6.4 lists them. The table shows that the counts move with the cutoff, but the pattern does not:
at 50, 60 and 70 the share of "both wrong" is roughly four to five times larger in domain B than in domain A, and "both right" shrinks.

Every test question in each domain is put in one of four groups: **both right, only the non-generative system right, only the generative system right, both wrong.**
''')

code(r'''
rows_sens = []
for c in (50, 60, 70):
    for d in DOMAINS:
        (rn, bn), (rg, bg) = R[("non-generative", d)], R[("generative", d)]
        counts = Counter(sort_into_groups(bn, bg, c))
        agree = np.mean([(s >= c) == (token_f1(r["pred"], r["golds"]) >= 0.5) for rows, b in ((rn, bn), (rg, bg)) for r, s in zip(rows, b)])
        rows_sens.append({"cutoff": c, "domain": d, **{g: counts[g] for g in GROUPS}, "agreement with token F1 >= 0.5": f"{100 * agree:.0f}%"})
display(pd.DataFrame(rows_sens).set_index(["cutoff", "domain"]))
''')

code(r'''
LABELS, GROUP_TABLE = {}, {}
for d in DOMAINS:
    (rn, bn), (rg, bg) = R[("non-generative", d)], R[("generative", d)]
    LABELS[d] = sort_into_groups(bn, bg, CUTOFF)
    counts = Counter(LABELS[d])
    GROUP_TABLE[d] = [counts[g] for g in GROUPS]

table = pd.DataFrame({f"{LABEL[d]}": [f"{n}  ({100 * n / sum(GROUP_TABLE[d]):.0f}%)" for n in GROUP_TABLE[d]] for d in DOMAINS}, index=GROUPS)
display(Markdown(f"**Groups at cutoff {CUTOFF}** (number of test questions, BM25 retrieval)"))
display(table)

fig, ax = plt.subplots(figsize=(7, 2.6))
left = {d: 0 for d in DOMAINS}
colors = ["#59A14F", "#4C78A8", "#F58518", "#B07AA1"]
for g, color in zip(range(4), colors):
    vals = [100 * GROUP_TABLE[d][g] / sum(GROUP_TABLE[d]) for d in DOMAINS]
    ax.barh([LABEL[d] for d in DOMAINS], vals, left=[left[d] for d in DOMAINS], label=GROUPS[g], color=color)
    for d, v in zip(DOMAINS, vals):
        left[d] += v
ax.set_xlabel("% of test questions"); ax.legend(ncol=2, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.35))
plt.tight_layout(); plt.show()
''')

md(r'''
### 6.2 Examples from every group, in both domains
Three random examples per group (fixed seed), with the input, what each system output, and the reference answer. The last column says whether BM25 put the chunk
containing the reference answer in the top 5; for a wrong generative answer, "False" means **retrieval missed** and "True" means the model **had the passage and still got it wrong**.
''')

code(r'''
def short(text, n=170):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."

EXAMPLES_BY_GROUP = {}
for d in DOMAINS:
    (rn, bn), (rg, bg) = R[("non-generative", d)], R[("generative", d)]
    EXAMPLES_BY_GROUP[d] = pick_examples(rn, rg, bn, bg, LABELS[d], per_group=3)
    for g in GROUPS:
        display(Markdown(f"#### {LABEL[d]}: {g}  ({GROUP_TABLE[d][GROUPS.index(g)]} questions)"))
        ex = EXAMPLES_BY_GROUP[d][g]
        if not ex:
            print("  (this group is empty)")
            continue
        df = pd.DataFrame([{"question": short(e["question"], 110), "reference answer": short(e["reference"]),
                            "non-generative output": short(e["non_generative"]), "generative output": short(e["generative"]),
                            "BERTScore (non-gen / gen)": f"{e['bertscore_non_generative']} / {e['bertscore_generative']}",
                            "chunk with the answer retrieved?": e["retrieval_found_passage"]} for e in ex])
        display(df)
''')

md(r'''
### 6.3 What kind of errors does each system make?
Every wrong answer (BERTScore under the cutoff) gets one label, checked in this order: **retrieval missed** (the chunk that holds the reference answer is not in the top 5),
**abstained** ("I don't know"), **too long** (more than twice the reference length), **too short** (less than half), or **other wrong**. Everything except "retrieval missed" is a case where
the system *had* the passage: the model misread it, copied the wrong part, or gave a differently sized answer.

A caution when reading "too long" and "too short": these are sometimes **correct answers that are sized differently from the reference** (for example "FIP virus (FIPV), a virulent mutant
strain of ..." for the reference "FIP virus (FIPV)"), and BERTScore penalises the difference in length. So part of the "had the passage but still wrong" count is a mismatch in how much of the
sentence the reference marks as the answer, not a misreading. This is most visible in domain B, whose references are longer (about 12 words) and less consistent.
''')

code(r'''
KINDS = {}
for (system, d), (rows, bert) in R.items():
    KINDS[(system, d)] = Counter(error_kind(r, s, CUTOFF) for r, s in zip(rows, bert))
cols = {}
for system in ("non-generative", "generative"):
    for d in DOMAINS:
        n, k = len(R[(system, d)][0]), KINDS[(system, d)]
        wrong = sum(v for key, v in k.items() if key)
        cols[f"{system}, {d}"] = [k[e] for e in ERROR_KINDS] + [wrong, n - wrong]
display(pd.DataFrame(cols, index=ERROR_KINDS + ["wrong in total", "right"]))

print("Wrong answers split into 'retrieval missed' and 'had the passage but still wrong':")
for system in ("non-generative", "generative"):
    for d in DOMAINS:
        k = KINDS[(system, d)]
        wrong = sum(v for key, v in k.items() if key)
        print(f"  {system:15s} {LABEL[d]:32s} wrong {wrong:3d}: retrieval missed {k['retrieval missed']:3d} ({100 * k['retrieval missed'] / wrong:.0f}%), passage retrieved but misread {wrong - k['retrieval missed']:3d}")
''')

md(r'''
### 6.4 When BERTScore is fooled: a wrong answer that scores high
The assignment warns that BERTScore can give a high score to a wrong answer that resembles the right one ("20 mg" for "10 mg"). This list collects answers with BERTScore at or above the cutoff that
share few words with the reference (token F1 of 0.5 or less). `numbers_differ` marks the clear-cut cases: both texts contain a number and the numbers are different.
''')

code(r'''
hb_rows, hb_examples = [], []
for (system, d), (rows, bert) in R.items():
    found = high_but_wrong(rows, bert, CUTOFF)
    hb_rows.append({"system": system, "domain": d, "BERTScore >= cutoff but few shared words": len(found),
                    "of which a different number": sum(f["numbers_differ"] for f in found)})
    hb_examples += [{"system": system, "domain": d, **f} for f in found if f["numbers_differ"]]
display(pd.DataFrame(hb_rows).set_index(["system", "domain"]))
seen, ex = set(), []
for f in sorted(hb_examples, key=lambda x: -x["bertscore"]):
    if (f["domain"], f["question"]) not in seen:
        seen.add((f["domain"], f["question"])); ex.append(f)
display(pd.DataFrame([{"domain": f["domain"], "system": f["system"], "question": short(f["question"], 90), "reference": short(f["reference"], 40),
                       "answer": short(f["answer"], 40), "BERTScore": f["bertscore"]} for f in ex[:8]]))
''')

md(r'''
## 7. Extra: what if the system had not been adapted to domain B?
The assignment tests each system in its own domain. As an extra, this table tests domain-B questions with the domain-A systems, and with a reader that learned SQuAD first and then COVID-QA.
''')

code(r'''
def cross_table(retr):
    items = [("Non-generative: reader trained on SQuAD (A)", "exp1", "extractive", "squad"),
             ("Non-generative: reader trained on COVID-QA (B)", "exp2", "extractive", "covidqa"),
             ("Non-generative: trained on SQuAD, then COVID-QA", "exp2", "extractive", "squad+covidqa"),
             ("Generative: examples from SQuAD (A)", "exp1", "rag", "squad"),
             ("Generative: examples from COVID-QA (B)", "exp2", "rag", "covidqa")]
    out = []
    for title, exp, system, train in items:
        rows, bert = load_run(exp, system, train, "covidqa", retr)
        out.append({"system (tested on COVID-QA, n=539)": title, "BERTScore F1 [95% CI]": fmt(bert)})
    return pd.DataFrame(out).set_index("system (tested on COVID-QA, n=539)")
display(cross_table("bm25"))
''')

md(r'''
## 8. Appendix: the same analysis with a semantic retriever
The first version of the project used an Amazon Bedrock Knowledge Base (Titan embeddings) for retrieval. Its outputs were saved before the AWS resources were deleted.
It retrieved worse than BM25 here, so BM25 is the main setting above; this appendix shows whether the conclusions change.
''')

code(r'''
RK = MAIN["bedrock_kb"]
TABLE_KB, MEANS_KB = results_table(RK, "Knowledge Base")
display(Markdown("**BERTScore F1 with the Knowledge Base retriever**"))
display(TABLE_KB)
rows_kb = []
for d in DOMAINS:
    counts = Counter(sort_into_groups(RK[("non-generative", d)][1], RK[("generative", d)][1], CUTOFF))
    rows_kb.append({"domain": d, **{g: counts[g] for g in GROUPS}})
display(pd.DataFrame(rows_kb).set_index("domain"))
display(cross_table("bedrock_kb"))
''')

md(r'''
## 9. Evidence for the closing paragraphs
Numbers and observations from the cells above, collected in one place to use when writing the paragraphs in section 10 (they are measurements, not the explanation).
''')

code(r'''
(nA, nB), (gA, gB) = MEANS["non-generative"], MEANS["generative"]
(vA, vB) = VOCAB.iloc[0]["% of running words never seen"], VOCAB.iloc[1]["% of running words never seen"]
tr = {d: len(by_split(DATA[d][2], "train")) for d in DOMAINS}
print(f"- BERTScore, non-generative: A {nA:.1f} -> B {nB:.1f} (drop {nA - nB:.1f}, {100 * (nA - nB) / nA:.0f}% of A).")
print(f"- BERTScore, generative:     A {gA:.1f} -> B {gB:.1f} (drop {gA - gB:.1f}, {100 * (gA - gB) / gA:.0f}% of A).")
print(f"- Difference in drops {dd['difference']:.1f} points, interval [{dd['lo']:.1f}, {dd['hi']:.1f}].")
print(f"- Both wrong: {GROUP_TABLE['squad'][3]} of {sum(GROUP_TABLE['squad'])} questions in A, {GROUP_TABLE['covidqa'][3]} of {sum(GROUP_TABLE['covidqa'])} in B.")
print(f"- Only generative right: {GROUP_TABLE['squad'][2]} in A, {GROUP_TABLE['covidqa'][2]} in B. Only non-generative right: {GROUP_TABLE['squad'][1]} in A, {GROUP_TABLE['covidqa'][1]} in B.")
for system in ("non-generative", "generative"):
    for d in DOMAINS:
        k = KINDS[(system, d)]
        top = [(e, k[e]) for e in ERROR_KINDS if k[e]]
        print(f"- {system} errors in {d}: " + ", ".join(f"{e} {n}" for e, n in top))
print(f"- Training questions: {tr['squad']:,} in A vs {tr['covidqa']:,} in B. Average answer length: see the table in section 1.")
print(f"- Share of running words in the test text never seen in the same domain's training text: A {vA}%, B {vB}%.")
print(f"- Share of domain-B running words never seen in SQuAD's training text: {VOCAB.iloc[2]['% of running words never seen']}%.")
nd = {(r['system'], r['domain']): r['of which a different number'] for r in hb_rows}
print(f"- Answers BERTScore calls right although the number differs: {sum(nd.values())} (each system counted separately, so one question can appear twice).")
''')

md(r'''
## 10. Why it worked in domain A and what changed in domain B
*These paragraphs have to be in my own words. The section 9 evidence and the section 6 examples are what to point to.*

**TODO (my words): the non-generative system.** Why did it work in domain A? What changed in domain B: the vocabulary, the kind of text, or something it never saw?

**TODO (my words): the generative system.** Same questions for the generative system.

**TODO (my words): which system held up better across the two domains, and why.**

**TODO (my words): was domain B harder in the way I expected in my proposal?**
''')

md(r'''
## Notes on reproducing this
- This notebook runs from the saved outputs in `results/` and the BERTScore cache `results/bertscore_cache.json`, so it needs no AWS access and no GPU.
- To re-run the systems: train the readers with `python -m rds.reader.train_reader --train-domain squad` (about 5 minutes on a GPU) and `--train-domain covidqa --epochs 4` (under a minute),
  then run `python scripts/run_experiments.py --systems extractive,rag --retriever bm25 --experiments exp1,exp2` (the generative runs call Amazon Nova Lite on Bedrock and cost about USD 0.25 each).
- The generative system is not perfectly repeatable even at temperature 0, so a re-run can differ by a few answers.
- Each result is one run on one sample; the intervals describe the sampling of test questions, not the run-to-run variation of the language model.
''')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-run", action="store_true")
    p.add_argument("--force", action="store_true", help="overwrite the notebook even if its closing paragraphs were written")
    a = p.parse_args()
    # The notebook is the student's deliverable: once the TODO placeholders are replaced by their own paragraphs,
    # rebuilding from this script would destroy that text, so refuse unless --force is given.
    if OUT.exists() and "TODO (my words)" not in OUT.read_text(encoding="utf-8") and not a.force:
        raise SystemExit(f"{OUT} no longer has the TODO placeholders (the paragraphs were written). Not overwriting; use --force to rebuild.")
    nb = nbf.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                    "language_info": {"name": "python"}})
    OUT.parent.mkdir(exist_ok=True)
    if not a.no_run:
        from nbclient import NotebookClient

        os.environ.setdefault("PYTHONPATH", "src")
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nbf.write(nb, OUT)
    print(f"wrote {OUT} ({len(CELLS)} cells, {'not run' if a.no_run else 'run, outputs saved'})")


if __name__ == "__main__":
    main()
