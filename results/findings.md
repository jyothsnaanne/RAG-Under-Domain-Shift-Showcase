# Findings so far (bolts B1–B2, measured on the real data)

All numbers are produced by `make retrieval` and `make baseline`. Raw files: `retrieval_bm25.json`, `summary.md`.

## 1. Retrieval already degrades under domain shift

| BM25, k chunks | SQuAD test (2,229 chunks, 500 q) | COVID-QA test (778 chunks, 539 q) | Drop |
|---|---|---|---|
| recall@1 | 76.8% | 66.1% | −10.7 pts |
| recall@5 | 92.4% | 87.0% | −5.4 pts |
| recall@10 | 95.6% | 91.5% | −4.1 pts |

The COVID-QA collection is about **3× smaller**, yet retrieval is **worse**. Its chunks come from
29 long papers on closely related topics, so many chunks look alike, and keyword search finds it
harder to put the right one first. Recall@1 drops the most. This matters for any system that
reads only its top passage.

## 2. Token F1 is biased by answer length, which is why BERTScore and length are reported too

The no-training lexical baseline (return the retrieved sentence with the most question words)
scores **14.8 token F1 on SQuAD but 31.2 on COVID-QA**: higher on the "harder" domain. COVID-QA
reference answers are about 12 words long, close to sentence length, while SQuAD answers are about
3 words. A sentence-length prediction therefore overlaps more with a COVID-QA reference. Raw F1
gaps between domains partly reflect answer length, not understanding. The evaluation therefore
also reports BERTScore F1 and the average predicted length (ADR-005), and compares systems
*within* a domain before comparing domains.

## 3. Upper bound on what a perfect reader could reach

With k=5, at most 92.4% (SQuAD) and 87.0% (COVID-QA) of questions can be answered, because the rest
never retrieve a passage containing the answer. Errors in these questions are labelled
`retrieval_miss` in the error analysis (lexical baseline: 70 of 398 wrong COVID-QA answers).

## 4. Bedrock Knowledge Base (Titan V2 embeddings) retrieves *worse* than BM25 on both domains

Measured 2026-11-21 on the deployed Knowledge Base (us-east-2, same 3,007 test chunks as BM25;
`results/retrieval_bedrock_kb.json`):

| Domain | Retriever | recall@1 | recall@5 | recall@10 |
|---|---|---|---|---|
| SQuAD (500 q) | BM25 | 76.8% | 92.4% | 95.6% |
| SQuAD (500 q) | Knowledge Base | 67.6% | 87.2% | 92.6% |
| COVID-QA (539 q) | BM25 | 66.1% | 87.0% | 91.5% |
| COVID-QA (539 q) | Knowledge Base | 44.7% | 68.8% | 77.2% |

The semantic retriever loses on both, and the gap is much larger on COVID-QA (recall@5 -18.2 points
vs. -5.2 on SQuAD). A plausible reason (not yet tested): SQuAD questions reuse the paragraph's own
words, which suits BM25, and COVID-QA's long, similar papers make dense retrieval struggle with
specialist terms. This is a hypothesis to check, not a finding. It also means generative RAG
(B5) should be run with both retrievers, as planned, so retrieval is not confounded with answering.

## 5. B5 results: Experiment 1 and Experiment 2 (token F1 first, BERTScore F1 below)

Measured 2026-11-21. Test sets: SQuAD 500 questions, COVID-QA 539. Top-5 passages, Nova Lite
(`us.amazon.nova-lite-v1:0`), prompt v2, three few-shot examples. Files: `results/bm25/summary.md`,
`results/kb/summary.md`, predictions in `results/*/predictions/`. Each cell is a single run on one
sample, with no significance test yet, so differences of a few points are not established.

**Experiment 1: trained / prompted on SQuAD only, tested on both domains (token F1)**

| System | Retriever | SQuAD | COVID-QA | Drop |
|---|---|---|---|---|
| Lexical baseline | BM25 | 14.8 | 31.2 | rises (answer length, see section 2) |
| Extractive reader | BM25 | 71.5 | 49.6 | -21.9 |
| Generative RAG | BM25 | 85.5 | 59.2 | -26.3 |
| Extractive reader | Knowledge Base | 68.5 | 39.7 | -28.8 |
| Generative RAG | Knowledge Base | 80.4 | 47.7 | -32.7 |

Exact match: extractive 65.2 -> 28.2 and RAG 76.2 -> 33.0 (BM25).

**Experiment 2: COVID-QA test only, what is recovered by training on COVID-QA (token F1)**

| System | Trained / examples from | BM25 | Knowledge Base |
|---|---|---|---|
| Extractive reader | SQuAD | 49.6 | 39.7 |
| Extractive reader | COVID-QA only | 42.3 | 33.8 |
| Extractive reader | SQuAD, then COVID-QA | 57.2 | 46.5 |
| Generative RAG | SQuAD examples | 58.8 | 48.1 |
| Generative RAG | COVID-QA examples | 61.6 | 49.7 |

**Main metric: BERTScore F1** (roberta-large, rescaled with the standard baseline; scored 2026-11-21
on the saved predictions, `bertscore_f1` column in `results/*/summary.md`)

| Experiment 1 | Retriever | SQuAD | COVID-QA | Drop |
|---|---|---|---|---|
| Lexical baseline | BM25 | 9.9 | 19.2 | rises |
| Extractive reader | BM25 | 75.2 | 44.0 | -31.2 |
| Generative RAG | BM25 | 86.0 | 53.4 | -32.6 |
| Lexical baseline | Knowledge Base | 9.9 | 14.0 | rises |
| Extractive reader | Knowledge Base | 73.5 | 34.9 | -38.6 |
| Generative RAG | Knowledge Base | 82.0 | 42.2 | -39.9 |

| Experiment 2 (COVID-QA test) | Trained / examples from | BM25 | Knowledge Base |
|---|---|---|---|
| Extractive reader | SQuAD | 44.0 | 34.9 |
| Extractive reader | COVID-QA only | 35.9 | 26.8 |
| Extractive reader | SQuAD, then COVID-QA | 52.4 | 40.6 |
| Generative RAG | SQuAD examples | 52.8 | 42.5 |
| Generative RAG | COVID-QA examples | 56.1 | 44.4 |

With BERTScore the drops from SQuAD to COVID-QA are larger than with token F1 (about 31-33 points
with BM25, 39-40 with the Knowledge Base), the ranking of the systems is unchanged, and the gain from
SQuAD-then-COVID-QA training is +8.4 (BM25) and +5.8 (KB); COVID-QA examples add +3.2 and +1.9 for
RAG. The lexical baseline still scores higher on COVID-QA under BERTScore (19.2 vs 9.9), so the
answer-length explanation in section 2 is not fully removed by switching metric; its predictions are
whole sentences (about 30 words) against gold answers of about 3 words (SQuAD) and 12 words
(COVID-QA). Treat the lexical row as a floor, not as a comparison between domains.

What the numbers show (observations, not yet tested for significance):
- Both systems lose accuracy on COVID-QA, and the generative system loses more points than the
  extractive one, although it stays ahead in absolute terms. Part of the COVID-QA gap is retrieval:
  recall@5 falls from 92.4% to 87.0% (BM25) and from 87.2% to 68.8% (Knowledge Base).
- Training the reader on COVID-QA alone is worse than SQuAD alone (-7.3 BM25, -5.9 KB): 1,480
  questions are too few to train from scratch. SQuAD first, then COVID-QA, is best (+7.6 BM25, +6.7 KB).
- For RAG, swapping the three few-shot examples to COVID-QA gives a smaller gain (+2.7 BM25, +1.5 KB).
- With the Knowledge Base, RAG abstains ("I don't know") on 6.5% of COVID-QA questions against 1.7%
  with BM25, consistent with its lower recall.
- The Knowledge Base scores below BM25 in every row; BM25 is the stronger retriever in this setup.

Cost of B5 with Nova Lite (from the repo's price table, not re-checked against the AWS pricing page):
about USD 0.25 per retriever (4 RAG runs each), USD 0.51 in total with the trial.

## 6. B8 analysis: significance tests and error analysis

Computed 2026-11-21 by `scripts/analyze_results.py` from the saved predictions (no AWS calls). Full
tables with 95% bootstrap intervals: `results/analysis.md`; sampled wrong answers:
`results/error_examples.md`. Intervals resample questions (10,000 times, seed 42); there is no correction
for the roughly 20 comparisons, and one run per cell, so run-to-run variation of Nova Lite is not covered.

**Which differences are real (BERTScore F1 points, 95% interval excludes 0):**

| Finding | BM25 | Knowledge Base |
|---|---|---|
| Domain drop, extractive (SQuAD test - COVID-QA test) | +31.2 [26.4, 36.1] | +38.6 [33.8, 43.4] |
| Domain drop, RAG | +32.6 [28.4, 36.8] | +39.9 [35.2, 44.4] |
| RAG better than extractive, SQuAD test | +10.8 [7.4, 14.4] | +8.6 [5.5, 11.7] |
| RAG better than extractive, COVID-QA test | +9.4 [6.3, 12.5] | +7.3 [4.4, 10.2] |
| Extractive: SQuAD then COVID-QA, vs SQuAD only | +8.4 [5.3, 11.3] | +5.7 [3.1, 8.4] |
| Extractive: COVID-QA only, vs SQuAD only | -8.1 [-11.8, -4.4] | -8.1 [-11.4, -4.7] |
| RAG: COVID-QA examples vs SQuAD examples | +3.2 [1.3, 5.1] | +1.9 [-0.2, 3.9] (not significant) |

- Every headline effect is significant except the last cell: swapping the three few-shot examples helps RAG
  a little with BM25 and is not distinguishable from zero with the Knowledge Base.
- The domain drop is about the same for RAG and the extractive reader (the two intervals overlap almost
  completely), so the data do not show that one system is more robust to the shift. The generative system is
  ahead in absolute score on both domains.
- BM25 beats the Knowledge Base significantly for RAG (SQuAD +4.0, COVID-QA +11.3) and for the extractive
  reader on COVID-QA (+9.2); for the extractive reader on SQuAD the difference is not significant (+1.7 [-1.2, 4.7]).

**Why answers are wrong** (token F1 < 0.5; one label each, categories defined in `results/analysis.md`):

| Run (BM25) | wrong / n | retrieval miss | abstained | semantically close | too long | too short | other |
|---|---|---|---|---|---|---|---|
| RAG, SQuAD | 62 / 500 | 27 | 0 | 4 | 15 | 2 | 14 |
| RAG, COVID-QA | 219 / 539 | 67 | 0 | 3 | 20 | 94 | 35 |
| Extractive, SQuAD | 136 / 500 | 30 | 0 | 10 | 25 | 17 | 54 |
| Extractive, COVID-QA | 269 / 539 | 69 | 0 | 3 | 13 | 147 | 37 |

- **Retrieval misses** are 44% of RAG's SQuAD errors and 31% of its COVID-QA errors; with the Knowledge Base
  they are 157 of 280 RAG errors on COVID-QA. Every abstention ("I don't know") happened on a question whose gold chunk was
  not retrieved, so the grounding rule abstains where it should and not where the evidence was available.
- **Too-short answers are the largest COVID-QA error type** (94 of 219 for RAG, 147 of 269 for the extractive
  reader). SQuAD-style systems return a short phrase, while COVID-QA reference answers average about 12 words
  and are often a clause or list. Part of the measured drop is therefore a mismatch in answer style (and the
  metrics' reward for matching length), not only a loss of understanding. This is an interpretation from the
  counts and from 4 sampled examples per category; it has not been tested (for example by letting the RAG prompt
  give longer answers, which would need a new prompt version).
- **Some COVID-QA questions cannot be answered from the question alone**: two of the four sampled retrieval
  misses were "What is the conclusion of this report?" and "What was the conclusion of this study?", which name
  no paper. Their share of all 67 misses was not counted. Reference answers are also inconsistent in form
  (fragments such as "4-7" or "an arthropod-borne virus (arbovirus").
- By question type (BM25 RAG, BERTScore) `where` is the weakest on COVID-QA (31.1, n = 16) and `when` the
  strongest on SQuAD (97.7, n = 34); most groups have fewer than 30 questions, so these are noisy.

## 7. B6 results: the agent (Experiment 1 only)

Measured 2026-11-21/22: Strands agent, Nova Lite, the SQuAD-trained reader available as a tool, 8-tool-call
cap, same questions as sections 5-6 (`exp1__agent__*` in `results/*/summary.md`, tests in
`results/analysis.md`, sections B and E). Single runs; intervals as in section 6.

| System | Retriever | SQuAD BERTScore | COVID-QA BERTScore | Drop | Cost (both sets) |
|---|---|---|---|---|---|
| Extractive reader | BM25 | 75.2 | 44.0 | -31.2 | free (local) |
| Generative RAG | BM25 | 86.0 | 53.4 | -32.6 | USD 0.11 |
| Agent | BM25 | 77.3 | 46.8 | -30.5 | USD 0.79 |
| Extractive reader | Knowledge Base | 73.5 | 34.9 | -38.6 | free (local) |
| Generative RAG | Knowledge Base | 82.0 | 42.2 | -39.9 | USD 0.11 |
| Agent | Knowledge Base | 74.9 | 37.6 | -37.3 | USD 0.89 |

- **The agent scored below plain RAG on both domains** (BERTScore, agent minus RAG): BM25 -8.7 [-11.9, -5.5]
  on SQuAD and -6.6 [-9.6, -3.5] on COVID-QA; Knowledge Base -7.1 and -4.5, all intervals exclude 0.
  Against the extractive reader it is about equal: +2.1 [-1.1, +5.3] and +1.5 on SQuAD (not significant),
  +2.8 [+0.1, +5.5] on COVID-QA with either retriever (borderline).
- **The domain drop for the agent is about the same as for the other two systems** (30.5 with BM25,
  37.3 with the Knowledge Base), so the agent is not more robust to the shift either.
- **It costs more and is slower:** about USD 0.0008 per question against about 0.0001 for RAG
  (roughly 7x), and 3.4-4.4 s against about 1 s. Recorded cost of the four full runs: USD 1.68; failed
  attempts are not metered, so the true figure is slightly higher.
- **Part of the deficit comes from the 8-call cap.** The agent hit the cap on 7.2% (SQuAD) and 7.8% (COVID-QA)
  of questions with BM25 and on 8.0% and 12.2% with the Knowledge Base, and each of those became
  "I don't know". In 27 of 36, 24 of 42, 24 of 40 and 20 of 66 of these cases the gold chunk had been
  retrieved at some point in its searches, so the agent often had the evidence and kept calling tools
  anyway, against its instruction to search at most once more. Without the limit-hit questions the agent
  scores 82.9 / 51.4 (BM25) and 80.8 / 44.6 (KB), but that subset is not a fair comparison with the full
  runs. Whether a higher cap or a stricter prompt would close the gap to RAG was not tested.
- **Reliability fixes were needed before the runs could finish** (see ADR-008): one runaway question used 87
  tool calls and USD 0.22 in the trial, and Bedrock returned temporary errors that stopped a run three times.
  Across the 2,078 evaluated questions one ended in an unrecoverable error (an answer longer than the output
  limit) and was recorded as "I don't know".
- **The agent is not fully repeatable even at temperature 0:** in the pre-deployment smoke test the same question
  ("What is the main cause of HIV-1 infection in children?") hit the 8-call cap in one run and was answered
  correctly in the next. Each full run is therefore one draw, which adds to the uncertainty of the agent rows.
- The agent's "recall@5" in the summary tables counts every chunk it saw across all searches, so it is
  higher than for the single-search systems and not comparable with them.

## Next measurements
- Optional: raise the cap or tighten the agent prompt (new prompt version) and rerun the agent, to see whether the gap to RAG is the loop behaviour.
- Optional: a longer-answer prompt (new `PROMPT_VERSION`) to test how much of the COVID-QA drop is answer length.
