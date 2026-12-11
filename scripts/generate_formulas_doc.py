"""Write docs/FORMULAS.md: every formula the project uses, with a worked example computed by running the project code.

  python scripts/generate_formulas_doc.py                                  # docs/FORMULAS.md (with code locations)
  python scripts/generate_formulas_doc.py --showcase --out ../x/FORMULAS.md  # public copy: no code paths or links

Needs data/processed, models/reader-squad and the BERTScore model (roberta-large) for a few examples; every number in the
output is produced by this script, none is typed by hand.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path

import numpy as np

from rds.data.etl import Document, Question, chunk_document, link_gold_chunks, question_type, stratified_sample
from rds.evaluation.analysis import mean_ci, paired_bootstrap
from rds.evaluation.assignment import drop_difference, error_kind, high_but_wrong
from rds.evaluation.metrics import _f1, exact_match, normalize
from rds.generative.bedrock_rag import PRICE_PER_1K
from rds.reader.lexical import LexicalSentenceReader
from rds.retrieval.base import Passage, recall_at_k
from rds.retrieval.bm25 import BM25Retriever, tokenize

PARTS: list[str] = []
SHOWCASE = False


def add(text: str = "") -> None:
    PARTS.append(text.rstrip("\n"))


def code(where: str) -> None:
    if not SHOWCASE:
        add(f"**Code:** {where}\n")


def table(rows: list[list], header: list[str]) -> None:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    add("\n".join(lines))


def data_prep() -> None:
    add("## 1. Data preparation")
    add("### 1.1 Chunking")
    add("Each document is cut into chunks of `max_words` words that overlap by `overlap_words` words, so a chunk starts every "
        "`step = max_words - overlap_words` words. Defaults: 200 and 50, so step = 150. Chunk *k* covers words `[150k, 150k + 200)`; "
        "the last chunk stops at the end of the document.\n")
    code("`src/rds/data/etl.py`, `chunk_document`")
    doc = Document("demo:doc", "demo", "test", "Demo", " ".join(f"w{i}" for i in range(500)))
    chunks = chunk_document(doc)
    ranges = [(int(c.text.split()[0][1:]), int(c.text.split()[-1][1:]) + 1) for c in chunks]
    add(f"**Worked example** (a 500-word document, words named w0 to w499): step = 200 - 50 = 150, so {len(chunks)} chunks:\n")
    table([[c.chunk_id.split('#')[1], f"{a} to {b - 1}", b - a] for c, (a, b) in zip(chunks, ranges)], ["chunk", "words", "length"])

    add("### 1.2 Gold chunk (which chunk contains the reference answer)")
    add("A chunk is *gold* for a question if it fully contains the reference answer span: "
        "`chunk.start <= answer_start` and `answer_start + len(answer) <= chunk.end` (character offsets).\n")
    code("`src/rds/data/etl.py`, `link_gold_chunks`")
    out = []
    for name, lo, hi in [("answer inside the overlap (w180 to w184)", 180, 185), ("answer crossing a chunk edge (w195 to w204)", 195, 205)]:
        ans = " ".join(f"w{i}" for i in range(lo, hi))
        q = Question("q", "demo", "test", doc.doc_id, "?", [ans], [doc.text.find(ans)], "what")
        link_gold_chunks([q], {doc.doc_id: chunks})
        out.append([name, ", ".join(c.split("#")[1] for c in q.gold_chunk_ids)])
    add("**Worked example** (same document; chunk 0 holds w0 to w199, chunk 1 holds w150 to w349):\n")
    table(out, ["reference answer", "gold chunks"])

    add("### 1.3 Question type")
    add("The question type is the first wh-word found in the question (`what, which, who, whose, when, where, why, how`; "
        "`whom` and `whose` count as `who`), otherwise `other`.\n")
    code("`src/rds/data/etl.py`, `question_type`")
    qs = ["Which receptor does the virus use?", "The treaty was signed by whom?", "Mother-to-child transmission is the main cause of what?", "Name the capital."]
    table([[q, question_type(q)] for q in qs], ["question", "type"])

    add("### 1.4 Stratified test sample (largest-remainder allocation)")
    add("To draw *n* questions while keeping the mix of question types: group size `g_t`, total `N`; exact share `e_t = n * g_t / N`; "
        "give each type `floor(e_t)`; hand the remaining `n - sum(floor)` questions to the types with the largest fractional part `e_t - floor(e_t)`; "
        "then sample that many questions per type with a fixed seed (42).\n")
    code("`src/rds/data/etl.py`, `stratified_sample`")
    sizes = {"what": 47, "who": 33, "how": 20}
    items = [Question(f"{t}{i}", "demo", "dev", "d", "?", ["a"], [0], t) for t, k in sizes.items() for i in range(k)]
    picked = stratified_sample(items, 10)
    got = {t: sum(q.qtype == t for q in picked) for t in sizes}
    n_total = sum(sizes.values())
    exact = {t: 10 * k / n_total for t, k in sizes.items()}
    add(f"**Worked example** (n = 10 from N = {n_total}):\n")
    table([[t, k, f"{exact[t]:.2f}", math.floor(exact[t]), got[t]] for t, k in sizes.items()], ["type", "group size", "exact share", "floor", "sampled"])
    add("The single leftover question goes to `what` (largest fractional part, .70).\n")


def retrieval() -> None:
    add("## 2. Retrieval")
    add("### 2.1 Tokenising")
    add("Lower-case, keep runs of `a-z` and `0-9`, drop a fixed stop-word list (`the, a, of, what, how, ...`).\n")
    code("`src/rds/retrieval/bm25.py`, `tokenize`")
    add(f"`tokenize(\"What caused the plague in Europe?\")` returns `{tokenize('What caused the plague in Europe?')}`.\n")

    add("### 2.2 BM25 (Okapi) score")
    add("For a query `Q` and a chunk `D`:\n")
    add("```\nscore(D, Q) = sum over query tokens q of  IDF(q) * f(q, D) * (k1 + 1) / ( f(q, D) + k1 * (1 - b + b * |D| / avgdl) )\n"
        "IDF(q)      = ln( (N - n(q) + 0.5) / (n(q) + 0.5) )          if negative, replaced by  epsilon * average IDF\n```")
    add("`f(q, D)` = times `q` occurs in `D`; `|D|` = tokens in `D`; `avgdl` = average chunk length; `N` = number of chunks; `n(q)` = chunks containing `q`. "
        "Parameters: `k1 = 1.5`, `b = 0.75`, `epsilon = 0.25` (library defaults, as used in the code).\n")
    code("`src/rds/retrieval/bm25.py`, `BM25Retriever` (library `rank_bm25.BM25Okapi`)")
    texts = ["the plague spread across Europe in the fourteenth century", "Roman festivals honored many gods", "the plague bacterium Yersinia pestis spread by fleas"]
    chunks_d = [{"chunk_id": f"c{i}", "doc_id": f"d{i}", "text": t} for i, t in enumerate(texts)]
    ret = BM25Retriever(chunks_d)
    query = tokenize("what caused the plague in Europe")
    N, k1, b, eps = len(texts), 1.5, 0.75, 0.25
    toks = [tokenize(t) for t in texts]
    avgdl = sum(map(len, toks)) / N
    vocab = {w for t in toks for w in t}
    idf = {w: math.log(N - sum(w in t for t in toks) + 0.5) - math.log(sum(w in t for t in toks) + 0.5) for w in vocab}
    avg_idf = sum(idf.values()) / len(idf)
    idf = {w: (eps * avg_idf if v < 0 else v) for w, v in idf.items()}
    manual = []
    for t in toks:
        s = 0.0
        for q in query:
            f = t.count(q)
            s += idf.get(q, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avgdl))
        manual.append(s)
    lib = list(ret.index.get_scores(query))
    assert np.allclose(manual, lib), (manual, lib)
    add(f"**Worked example.** Three chunks, query tokens `{query}`; N = {N}, average length = {avgdl:.2f} tokens, average IDF = {avg_idf:.3f}.\n")
    table([[q, sum(q in t for t in toks), f"{idf.get(q, 0):.3f}"] for q in query], ["query token", "chunks containing it", "IDF used"])
    add("`caused` is in no chunk, so it adds nothing to any score.\n")
    add("`plague` occurs in 2 of 3 chunks, so its raw IDF `ln(1.5/2.5) = -0.511` is negative and is replaced by `0.25 * average IDF`. "
        "Scores (computed by hand with the formula above, and equal to the library's output):\n")
    table([[f"c{i}", f"{m:.4f}", f"{l:.4f}"] for i, (m, l) in enumerate(zip(manual, lib))], ["chunk", "by the formula", "by the library"])

    add("### 2.3 Recall@k")
    add("```\nrecall@k = (1 / N) * sum over questions of  1[ top-k retrieved chunks contain at least one gold chunk ]\n```")
    code("`src/rds/retrieval/base.py`, `recall_at_k`; `scripts/run_retrieval_eval.py`")
    ps = [Passage("c#3", "d", "", 9.0), Passage("c#1", "d", "", 7.0), Passage("c#7", "d", "", 5.0)]
    table([[1, recall_at_k(ps[:1], ["c#1"])], [2, recall_at_k(ps[:2], ["c#1"])]], ["k", "gold chunk c#1 in the top k?"])
    res = json.loads(Path("results/retrieval_bm25.json").read_text(encoding="utf-8"))
    add(f"**Measured with BM25:** recall@5 = {100 * res['squad']['recall@5']:.1f}% on {res['squad']['questions']} SQuAD questions "
        f"and {100 * res['covidqa']['recall@5']:.1f}% on {res['covidqa']['questions']} COVID-QA questions.\n")


def answer_scoring() -> None:
    add("## 3. Scoring an answer")
    add("### 3.1 Normalisation, exact match and token F1 (SQuAD style)")
    add("`normalize` lower-cases, removes punctuation, removes the articles `a, an, the`, and collapses spaces. "
        "Exact match is 1 if the normalised texts are equal. Token F1 compares the bags of words:\n")
    add("```\nP = common / len(prediction)     R = common / len(reference)     F1 = 2 * P * R / (P + R)\n```")
    add("`common` counts shared words with multiplicity. With several reference answers the best one is used.\n")
    code("`src/rds/evaluation/metrics.py`, `normalize`, `exact_match`, `token_f1`")
    rows = []
    for pred, gold in [("The usual dose is 10 mg daily", "10 mg"), ("20 mg", "10 mg"), ("10 mg", "10 mg")]:
        p, g = normalize(pred).split(), normalize(gold).split()
        common = sum((__import__("collections").Counter(p) & __import__("collections").Counter(g)).values())
        rows.append([pred, gold, " ".join(p), common, f"{_f1(pred, gold):.3f}", int(exact_match(pred, [gold]))])
    add("**Worked example:**\n")
    table(rows, ["prediction", "reference", "normalised prediction", "common words", "token F1", "exact match"])
    add("Note that the wrong number in `20 mg` still earns a token F1 of 0.5, because the word `mg` matches.\n")

    add("### 3.2 BERTScore F1 (the main metric)")
    add("Every token of the prediction and of the reference gets a contextual embedding from `roberta-large` (layer 17). With cosine similarity `cos`:\n")
    add("```\nP = (1 / |pred tokens|) * sum over pred tokens x of  max over ref tokens y of cos(x, y)\n"
        "R = (1 / |ref tokens|)  * sum over ref tokens y of  max over pred tokens x of cos(x, y)\n"
        "F = 2 * P * R / (P + R)\n"
        "rescaled F = (F - b) / (1 - b)          b = the baseline F for this model, measured on unrelated sentence pairs\n```")
    add("Rescaling makes 0 mean \"as similar as a random pair\" and 100 mean identical (scores can go below 0). With several references the best-matching one is used. "
        "Scores in this project are on the 0 to 100 scale.\n")
    code("`src/rds/evaluation/metrics.py`, `bertscore_f1` (library `bert-score`)")
    from bert_score import BERTScorer

    from rds.evaluation.metrics import _scorer
    resc = _scorer("roberta-large", 32)
    raw = BERTScorer(model_type="roberta-large", lang="en", rescale_with_baseline=False, batch_size=8)
    base_f = float(resc.baseline_vals[2])           # F baseline for roberta-large at its default layer (17)
    pairs = [("10 mg", "10 mg"), ("The usual dose is 10 mg daily", "10 mg"), ("20 mg", "10 mg"), ("a different drug entirely", "10 mg")]
    p_raw, r_raw, f_raw = raw.score([a for a, _ in pairs], [[b] for _, b in pairs])
    f_resc = resc.score([a for a, _ in pairs], [[b] for _, b in pairs])[2]
    add(f"**Worked example** (baseline b = {base_f:.4f} for roberta-large, English):\n")
    table([[a, bb, f"{float(p):.3f}", f"{float(r):.3f}", f"{float(f):.3f}", f"{(float(f) - base_f) / (1 - base_f):.3f}", f"{100 * float(fr):.1f}"]
           for (a, bb), p, r, f, fr in zip(pairs, p_raw, r_raw, f_raw, f_resc)],
          ["prediction", "reference", "P", "R", "F", "(F - b) / (1 - b)", "BERTScore used (x100)"])
    add("The two right-hand columns agree (the library applies exactly this rescaling). The wrong number `20 mg` still scores high, which is the "
        "weakness the error analysis looks for (section 7.3).\n")


def reader() -> None:
    add("## 4. The non-generative system")
    add("### 4.1 Lexical baseline (no training)")
    add("```\noverlap(sentence) = | tokens(question) intersect tokens(sentence) |  -  0.01 * rank of its passage\n```")
    add("It returns the sentence with the highest overlap among the 5 retrieved passages (the rank term breaks ties in favour of higher-ranked passages).\n")
    code("`src/rds/reader/lexical.py`")
    passages = [Passage("c#0", "d", "The Roman festival of Saturnalia honored the god Saturn. It was held in December.", 5.0),
                Passage("c#1", "d", "Ovid wrote a long poem describing Roman religious holidays. The poem is called Fasti.", 4.0)]
    ans = LexicalSentenceReader().answer("What poet wrote a long poem describing Roman religious holidays?", passages)
    add(f"**Worked example:** question tokens = `{sorted(set(tokenize('What poet wrote a long poem describing Roman religious holidays?')))}`; "
        f"the winning sentence is \"{ans.text}\" with score {ans.score:.2f} (7 shared tokens, minus 0.01 for rank 1).\n")

    add("### 4.2 Extractive reader: training loss")
    add("A DistilBERT with a span head gives, for every token, a start logit and an end logit. With the true start position `s*` and end position `e*`:\n")
    add("```\nL = ( CE(softmax(start logits), s*) + CE(softmax(end logits), e*) ) / 2          CE(p, y) = -ln p[y]\n```")
    code("`src/rds/reader/train_reader.py` (Hugging Face `AutoModelForQuestionAnswering`, `Trainer`)")
    import torch
    start = torch.tensor([[0.5, 2.0, 0.1, -1.0]])
    end = torch.tensor([[-0.5, 0.2, 1.8, 0.0]])
    ce = torch.nn.functional.cross_entropy
    ls, le = ce(start, torch.tensor([1])).item(), ce(end, torch.tensor([2])).item()
    add(f"**Worked example** (4 tokens, true span = token 1 to token 2): start loss = {ls:.4f}, end loss = {le:.4f}, L = {(ls + le) / 2:.4f}.\n")

    add("### 4.3 Training schedule")
    add("```\nsteps per epoch = ceil(windows / batch size)      total steps T = steps per epoch * epochs      warm-up W = int(0.1 * T)\n"
        "learning rate(t) = 3e-5 * t / W                   for t < W\n"
        "learning rate(t) = 3e-5 * (T - t) / (T - W)       for t >= W      (linear decay to 0)\n```")
    add("Long documents are cut into windows of 384 tokens with a stride of 128; a window without the answer is labelled with the first token, "
        "and only 10% of those \"empty\" windows are kept (`negative_keep = 0.1`).\n")
    code("`src/rds/reader/train_reader.py`, `tokenize_for_training`, `downsample_negatives`, `main`")
    rows = []
    for dom in ("squad", "covidqa"):
        cfg = json.loads(Path(f"models/reader-{dom}/training_config.json").read_text(encoding="utf-8"))
        spe = math.ceil(cfg["train_windows"] / cfg["batch_size"])
        T = int(spe * cfg["epochs"])
        W = int(0.1 * T)
        rows.append([dom, f"{cfg['train_questions']:,}", f"{cfg['train_windows']:,}", cfg["batch_size"], cfg["epochs"], f"{spe:,}", f"{T:,}", f"{W:,}",
                     f"{3e-5 * (W // 2) / W:.2e}", f"{3e-5 * (T - (T + W) // 2) / (T - W):.2e}"])
    add("**Worked example** (from the two trained readers' saved settings):\n")
    table(rows, ["domain", "questions", "windows", "batch", "epochs", "steps / epoch", "T", "W", "lr at W/2", "lr halfway through the decay"])

    add("### 4.4 Choosing the answer span at prediction time")
    add("For each retrieved passage (cut into windows if long) every span `(i, j)` with `i <= j < i + 64` tokens gets `score = start_logit[i] + end_logit[j]`. "
        "The best span over all windows and all 5 passages is returned, with its score as the confidence.\n")
    code("`src/rds/reader/extractive.py`, `LocalReader._best_span`")
    from rds.data.io import by_split, load_domain
    from rds.reader.extractive import LocalReader

    _docs, chunks_all, _qs = load_domain("data/processed", "squad")
    question = "What has to accounted for that causes no net force being the cause of constant velocity motion?"
    top = BM25Retriever(by_split(chunks_all, "test")).search(question, k=5)
    rd = LocalReader("models/reader-squad")
    best = rd.answer(question, top)
    ctx = next(p.text for p in top if p.chunk_id == best.chunk_id)
    enc = rd.tok(question, ctx, truncation="only_second", max_length=384, return_offsets_mapping=True, return_tensors="pt")
    enc.pop("offset_mapping")
    with torch.no_grad():
        o = rd.model(**{k: v.to(rd.device) for k, v in enc.items()})
    seq = enc.sequence_ids(0)
    lo, hi = seq.index(1), len(seq) - 1 - seq[::-1].index(1)
    sc = o.start_logits[0, lo:hi + 1][:, None] + o.end_logits[0, lo:hi + 1][None, :]
    n = sc.shape[0]
    idx = torch.arange(n)
    sc = sc.masked_fill(~((idx[None, :] >= idx[:, None]) & (idx[None, :] - idx[:, None] < 64)).to(sc.device), float("-inf"))
    i, j = divmod(int(torch.argmax(sc)), n)
    s_i, e_j = float(o.start_logits[0, lo + i]), float(o.end_logits[0, lo + j])
    assert abs((s_i + e_j) - best.score) < 1e-3
    add(f"**Worked example** (a SQuAD test question, answer \"{best.text}\" from chunk `{best.chunk_id}`): start logit = {s_i:.2f}, end logit = {e_j:.2f}, "
        f"score = {s_i:.2f} + {e_j:.2f} = {s_i + e_j:.2f}, which is the reader's reported confidence ({best.score:.2f}).\n")


def generative() -> None:
    add("## 5. The generative system and the agent")
    add("### 5.1 Cost of one answer")
    add("```\ncost (USD) = input_tokens / 1000 * price_in + output_tokens / 1000 * price_out\n```")
    add(f"Price table used in the code, USD per 1,000 tokens (input, output): Amazon Nova Lite = {PRICE_PER_1K['us.amazon.nova-lite-v1:0']}. "
        "These are the project's price assumptions and were not re-checked against the AWS price list.\n")
    code("`src/rds/generative/bedrock_rag.py`, `PRICE_PER_1K`, `BedrockRAG.generate`")
    pin, pout = PRICE_PER_1K["us.amazon.nova-lite-v1:0"]
    path = Path("results/bm25/predictions/exp2__rag__train-covidqa__test-covidqa__bm25.jsonl")
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    calc = row["input_tokens"] / 1000 * pin + row["output_tokens"] / 1000 * pout
    add(f"**Worked example** (one recorded COVID-QA answer): {row['input_tokens']:,} input tokens and {row['output_tokens']} output tokens give "
        f"{row['input_tokens']:,}/1000 x {pin} + {row['output_tokens']}/1000 x {pout} = USD {calc:.6f}; the run recorded USD {row['cost_usd']:.6f}.\n")

    add("### 5.2 Grounding score (the agent's check)")
    add("```\ngrounding(answer, passage) = | content words of the answer that appear in the passage | / | content words of the answer |\n```")
    add("\"Content words\" use the BM25 tokenizer (stop words removed). The agent's code replaces any answer whose cited passage scores below 0.8 with \"I don't know\", "
        "and the check also fails if the cited chunk was never retrieved.\n")
    code("`src/rds/agent/tools.py`, `grounding_score`; `src/rds/agent/qa_agent.py` (threshold 0.8)")
    from rds.agent.tools import grounding_score
    passage = "Mother-to-child transmission (MTCT) is the main cause of HIV-1 infection in children worldwide."
    rows = [[a, f"{grounding_score(a, passage):.2f}", "keep" if grounding_score(a, passage) >= 0.8 else "replace with I don't know"]
            for a in ["Mother-to-child transmission", "contaminated blood transfusions", "mother-to-child transmission of HIV-2"]]
    add(f"**Worked example** (passage: \"{passage}\"):\n")
    table(rows, ["answer", "grounding score", "agent action"])
    add("The check is a word-overlap test, so it catches an answer that is not in the passage, but not every wrong detail: `HIV-2` passes here because only the single "
        "word `2` is missing (4 of 5 content words are present, exactly 0.80). It is a guardrail, not a proof of correctness.\n")

    add("### 5.3 Limits on the agent")
    add("A question may use at most `max_tool_calls = 8` tool calls; the 9th request cancels the run and the answer becomes \"I don't know\". "
        "A temporary Bedrock error is retried up to 3 attempts in total.\n")
    code("`src/rds/agent/qa_agent.py`, `QAAgent`, `TRANSIENT_ERROR_CODES`")


def analysis() -> None:
    add("## 6. Statistics")
    add("### 6.1 Mean with a 95% bootstrap interval")
    add("Resample the test questions with replacement 10,000 times (seed 42), take the mean of each resample, and report the 2.5th and 97.5th percentiles of those means.\n")
    code("`src/rds/evaluation/analysis.py`, `mean_ci`")
    vals = [80, 60, 90, 70, 100, 40, 85, 55]
    ci = mean_ci(vals)
    add(f"**Worked example** (8 scores {vals}): mean = {ci['mean']:.2f}, 95% interval [{ci['lo']:.2f}, {ci['hi']:.2f}].\n")

    add("### 6.2 Difference between two systems on the same questions (paired)")
    add("```\ndiff = mean(a_i - b_i)      bootstrap the per-question differences; interval = 2.5th and 97.5th percentiles\n"
        "p = 2 * min( share of resampled means <= 0 , share of resampled means >= 0 )     significant if the interval excludes 0\n```")
    code("`src/rds/evaluation/analysis.py`, `paired_bootstrap`")
    a = [90, 70, 85, 60, 95, 75, 80, 65]
    b = [80, 70, 75, 55, 90, 70, 70, 60]
    r = paired_bootstrap(a, b)
    p_text = "p < 0.0001 (no resampled mean was at or below 0)" if r["p"] == 0 else f"p = {r['p']:.4f}"
    add(f"**Worked example** (system a = {a}, system b = {b}): mean difference = {r['diff']:.2f}, interval [{r['lo']:.2f}, {r['hi']:.2f}], {p_text}, "
        f"significant = {r['significant']}.\n")

    add("### 6.3 How much more one system loses in domain B (difference in drops)")
    add("```\ndrop_system = mean(score in A) - mean(score in B)          difference = drop_non-generative - drop_generative\n```")
    add("The four test sets contain different questions, so each is resampled independently (10,000 times, seed 42) and the interval is the 2.5th to 97.5th percentile of the resampled difference. "
        "The relative drop is `drop / mean score in A`.\n")
    code("`src/rds/evaluation/assignment.py`, `drop_difference`")
    cache = json.loads(Path("results/bertscore_cache.json").read_text(encoding="utf-8"))
    g = lambda exp, system, train, test: cache[f"{exp}__{system}__train-{train}__test-{test}__bm25"]["bert"]
    na, nb = g("exp1", "extractive", "squad", "squad"), g("exp2", "extractive", "covidqa", "covidqa")
    ga, gb = g("exp1", "rag", "squad", "squad"), g("exp2", "rag", "covidqa", "covidqa")
    dd = drop_difference(na, nb, ga, gb)
    add(f"**Worked example (the real results, BM25 retrieval, BERTScore):** non-generative {np.mean(na):.1f} in A and {np.mean(nb):.1f} in B (drop {dd['non_generative_drop']:.1f}, "
        f"{100 * dd['non_generative_drop'] / np.mean(na):.0f}% of A); generative {np.mean(ga):.1f} and {np.mean(gb):.1f} (drop {dd['generative_drop']:.1f}, "
        f"{100 * dd['generative_drop'] / np.mean(ga):.0f}% of A); difference in drops = {dd['difference']:.1f}, interval [{dd['lo']:.1f}, {dd['hi']:.1f}].\n")


def error_analysis() -> None:
    add("## 7. Error analysis rules")
    add("### 7.1 Right or wrong, and the four groups")
    add("A system is *right* on a question when its BERTScore is at least the cutoff, **60**. Each question goes to one group: both right, only the non-generative system right, "
        "only the generative system right, or both wrong.\n")
    code("`src/rds/evaluation/assignment.py`, `sort_into_groups`")
    table([[90, 90, "both right"], [90, 10, "only non-generative right"], [10, 90, "only generative right"], [59.9, 60, "only generative right (59.9 is just under the cutoff)"],
           [10, 10, "both wrong"]], ["non-generative BERTScore", "generative BERTScore", "group"])

    add("### 7.2 Kind of error (checked in this order, one label per wrong answer)")
    add("1. **retrieval missed**: the gold chunk is not among the 5 retrieved. 2. **abstained**: the answer is \"I don't know\". "
        "3. **too long**: more words than 2 x the reference. 4. **too short**: fewer words than 0.5 x the reference. 5. **other wrong**.\n")
    code("`src/rds/evaluation/assignment.py`, `error_kind`")
    mk = lambda pred, gold, hit=True: {"pred": pred, "golds": [gold], "retrieval_hit": hit}
    cases = [("gold chunk not retrieved", mk("x", "10 mg", False), 5), ("I don't know", mk("I don't know", "10 mg"), 0),
             ("12 words against a 2-word reference", mk(" ".join(["w"] * 12), "10 mg"), 20), ("1 word against an 8-word reference", mk("a", "a b c d e f g h"), 20),
             ("20 mg against 10 mg", mk("20 mg", "10 mg"), 40), ("10 mg against 10 mg", mk("10 mg", "10 mg"), 99)]
    table([[n, s, error_kind(r, s, 60) or "right"] for n, r, s in cases], ["case", "BERTScore", "label"])

    add("### 7.3 A wrong answer that BERTScore likes")
    add("An answer is flagged when `BERTScore >= cutoff` and `token F1 <= 0.5`. It is marked `numbers_differ` when both texts contain numbers and the sets of numbers are not equal "
        "(commas removed). The list needs a human read: some flagged answers are correct but shorter or reworded.\n")
    code("`src/rds/evaluation/assignment.py`, `high_but_wrong`")
    rows = [mk("20 mg", "10 mg"), mk("10 mg", "10 mg"), mk("the usual dose", "a daily dose of 10 mg")]
    for r, s in zip(rows, [86, 99, 70]):
        r["question"] = "dose?"
    found = high_but_wrong(rows, [86.0, 99.0, 70.0], 60)
    table([[f["answer"], f["reference"], f["bertscore"], f["token_f1"], f["numbers_differ"]] for f in found], ["answer", "reference", "BERTScore", "token F1", "numbers differ"])
    add("`10 mg` against `10 mg` is not flagged: it is right.\n")


def main() -> None:
    global SHOWCASE
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="docs/FORMULAS.md")
    p.add_argument("--showcase", action="store_true", help="public copy without code paths")
    a = p.parse_args()
    SHOWCASE = a.showcase
    add("# Formulas and rules used in this project")
    add("Author: Jyothsna Anne\n")
    add(f"Every formula the project uses, with a worked example that was computed by running the project's own code on {datetime.date.today().isoformat()}. "
        "The formulas and explanations are written from the code; every number in the worked examples is produced by `scripts/generate_formulas_doc.py`, not typed by hand." if not SHOWCASE else
        f"Every formula the project uses, with a worked example computed by running the project's own code on {datetime.date.today().isoformat()}. "
        "The formulas and explanations are written from the code; every number in the worked examples was produced by running it. The source code is private and available on request.")
    add()
    for fn in (data_prep, retrieval, answer_scoring, reader, generative, analysis, error_analysis):
        fn()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n\n".join(p for p in PARTS if p.strip()) + "\n", encoding="utf-8")   # blank line between blocks
    print(f"wrote {a.out} ({len(PARTS)} blocks)")


if __name__ == "__main__":
    main()
