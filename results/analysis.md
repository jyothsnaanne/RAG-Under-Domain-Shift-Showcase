# B8 analysis: significance and errors

Per-question scores on the saved predictions (BERTScore F1 and token F1, 0-100). 95% percentile-bootstrap intervals, 10,000 resamples of questions, seed 42. `*` = the interval excludes 0. No correction for multiple comparisons.

## A. Scores with 95% intervals (BERTScore F1)

| Run | BERTScore F1 [95% CI] | token F1 [95% CI] |
|---|---|---|
| `exp1__extractive__train-squad__test-squad__bm25` | 75.2 [72.1, 78.3] | 71.5 [67.8, 75.1] |
| `exp1__extractive__train-squad__test-covidqa__bm25` | 44.0 [40.4, 47.7] | 49.6 [46.2, 53.0] |
| `exp1__rag__train-squad__test-squad__bm25` | 86.0 [83.5, 88.4] | 85.5 [82.7, 88.1] |
| `exp1__rag__train-squad__test-covidqa__bm25` | 53.4 [50.1, 56.8] | 59.2 [56.0, 62.5] |
| `exp2__extractive__train-covidqa__test-covidqa__bm25` | 35.9 [32.3, 39.6] | 42.3 [38.9, 45.7] |
| `exp2__extractive__train-squad+covidqa__test-covidqa__bm25` | 52.4 [48.9, 56.0] | 57.1 [53.8, 60.6] |
| `exp2__rag__train-squad__test-covidqa__bm25` | 52.8 [49.5, 56.3] | 58.8 [55.6, 62.1] |
| `exp2__rag__train-covidqa__test-covidqa__bm25` | 56.1 [52.8, 59.4] | 61.5 [58.4, 64.7] |
| `exp1__agent__train-squad__test-squad__bm25` | 77.3 [74.2, 80.3] | 75.5 [72.1, 79.0] |
| `exp1__agent__train-squad__test-covidqa__bm25` | 46.8 [43.3, 50.5] | 52.7 [49.4, 56.1] |
| `exp1__extractive__train-squad__test-squad__bedrock_kb` | 73.5 [70.3, 76.6] | 68.5 [64.6, 72.2] |
| `exp1__extractive__train-squad__test-covidqa__bedrock_kb` | 34.8 [31.3, 38.4] | 39.7 [36.3, 43.1] |
| `exp1__rag__train-squad__test-squad__bedrock_kb` | 82.0 [79.2, 84.7] | 80.4 [77.2, 83.5] |
| `exp1__rag__train-squad__test-covidqa__bedrock_kb` | 42.2 [38.6, 45.8] | 47.7 [44.3, 51.3] |
| `exp2__extractive__train-covidqa__test-covidqa__bedrock_kb` | 26.8 [23.3, 30.2] | 33.8 [30.7, 37.1] |
| `exp2__extractive__train-squad+covidqa__test-covidqa__bedrock_kb` | 40.6 [36.9, 44.4] | 46.4 [43.1, 50.0] |
| `exp2__rag__train-squad__test-covidqa__bedrock_kb` | 42.5 [38.9, 46.2] | 48.1 [44.7, 51.7] |
| `exp2__rag__train-covidqa__test-covidqa__bedrock_kb` | 44.4 [40.9, 48.0] | 49.6 [46.3, 53.1] |
| `exp1__agent__train-squad__test-squad__bedrock_kb` | 74.9 [71.8, 78.0] | 73.0 [69.3, 76.5] |
| `exp1__agent__train-squad__test-covidqa__bedrock_kb` | 37.6 [34.0, 41.3] | 43.9 [40.5, 47.3] |

## B. Differences (A - B), BERTScore and token F1 points

| Comparison | Retriever | BERTScore diff [CI] | token-F1 diff [CI] |
|---|---|---|---|
| extractive: SQuAD test - COVID-QA test (Exp 1 domain drop) | BM25 | +31.2 [+26.4, +36.1] * | +21.9 [+16.8, +27.0] * |
| rag: SQuAD test - COVID-QA test (Exp 1 domain drop) | BM25 | +32.6 [+28.4, +36.8] * | +26.3 [+22.0, +30.4] * |
| agent: SQuAD test - COVID-QA test (Exp 1 domain drop) | BM25 | +30.5 [+25.8, +35.3] * | +22.9 [+18.1, +27.7] * |
| squad test: RAG - extractive (trained on SQuAD) | BM25 | +10.8 [+7.4, +14.4] * | +14.0 [+10.2, +17.9] * |
| squad test: agent - RAG | BM25 | -8.7 [-11.9, -5.5] * | -9.9 [-13.5, -6.5] * |
| squad test: agent - extractive | BM25 | +2.1 [-1.1, +5.3] | +4.1 [+0.6, +7.6] * |
| covidqa test: RAG - extractive (trained on SQuAD) | BM25 | +9.4 [+6.3, +12.5] * | +9.6 [+6.6, +12.6] * |
| covidqa test: agent - RAG | BM25 | -6.6 [-9.6, -3.5] * | -6.6 [-9.5, -3.6] * |
| covidqa test: agent - extractive | BM25 | +2.8 [+0.1, +5.5] * | +3.1 [+0.5, +5.7] * |
| COVID-QA test, extractive: SQuAD then COVID-QA - SQuAD only | BM25 | +8.4 [+5.3, +11.3] * | +7.6 [+4.6, +10.4] * |
| COVID-QA test, extractive: COVID-QA only - SQuAD only | BM25 | -8.1 [-11.8, -4.4] * | -7.3 [-11.1, -3.8] * |
| COVID-QA test, RAG: COVID-QA examples - SQuAD examples | BM25 | +3.2 [+1.3, +5.1] * | +2.7 [+0.8, +4.7] * |
| extractive: SQuAD test - COVID-QA test (Exp 1 domain drop) | Knowledge Base | +38.6 [+33.8, +43.4] * | +28.8 [+23.6, +33.8] * |
| rag: SQuAD test - COVID-QA test (Exp 1 domain drop) | Knowledge Base | +39.9 [+35.2, +44.4] * | +32.6 [+27.8, +37.2] * |
| agent: SQuAD test - COVID-QA test (Exp 1 domain drop) | Knowledge Base | +37.3 [+32.4, +42.2] * | +29.1 [+24.1, +34.0] * |
| squad test: RAG - extractive (trained on SQuAD) | Knowledge Base | +8.6 [+5.5, +11.7] * | +11.9 [+8.4, +15.4] * |
| squad test: agent - RAG | Knowledge Base | -7.1 [-10.3, -3.9] * | -7.4 [-10.8, -4.0] * |
| squad test: agent - extractive | Knowledge Base | +1.5 [-1.5, +4.5] | +4.5 [+1.2, +7.8] * |
| covidqa test: RAG - extractive (trained on SQuAD) | Knowledge Base | +7.3 [+4.4, +10.2] * | +8.0 [+5.3, +10.8] * |
| covidqa test: agent - RAG | Knowledge Base | -4.5 [-7.7, -1.4] * | -3.8 [-6.8, -0.9] * |
| covidqa test: agent - extractive | Knowledge Base | +2.8 [+0.1, +5.4] * | +4.2 [+1.8, +6.7] * |
| COVID-QA test, extractive: SQuAD then COVID-QA - SQuAD only | Knowledge Base | +5.7 [+3.1, +8.4] * | +6.7 [+4.4, +9.1] * |
| COVID-QA test, extractive: COVID-QA only - SQuAD only | Knowledge Base | -8.1 [-11.4, -4.7] * | -5.9 [-9.1, -2.7] * |
| COVID-QA test, RAG: COVID-QA examples - SQuAD examples | Knowledge Base | +1.9 [-0.2, +3.9] | +1.5 [-0.5, +3.5] |

**Retriever effect (BM25 - Knowledge Base), same questions, paired**

| System / test set | BERTScore diff [CI] | token-F1 diff [CI] |
|---|---|---|
| extractive on squad | +1.7 [-1.2, +4.7] | +3.0 [-0.5, +6.6] |
| extractive on covidqa | +9.2 [+6.3, +12.0] * | +9.9 [+6.9, +12.8] * |
| rag on squad | +4.0 [+1.1, +6.8] * | +5.1 [+1.8, +8.4] * |
| rag on covidqa | +11.3 [+8.1, +14.4] * | +11.5 [+8.2, +14.7] * |
| agent on squad | +2.4 [-0.9, +5.8] | +2.6 [-1.1, +6.3] |
| agent on covidqa | +9.2 [+5.6, +13.0] * | +8.7 [+5.3, +12.3] * |

## C. Why answers are wrong (token F1 < 0.5)

Each wrong answer gets one label, checked in this order: `retrieval_miss` (gold chunk not in the top 5), `abstained` ("I don't know"), `semantically_close` (BERTScore >= 60 although wording differs), `too_long` (more than 2x the gold length), `too_short` (less than half), `wrong_answer`.

| Run | wrong / n | retrieval_miss | abstained | semantically_close | too_long | too_short | wrong_answer |
|---|---|---|---|---|---|---|---|
| `exp1__extractive__train-squad__test-squad__bm25` | 136 / 500 | 30 | 0 | 10 | 25 | 17 | 54 |
| `exp1__extractive__train-squad__test-covidqa__bm25` | 269 / 539 | 69 | 0 | 3 | 13 | 147 | 37 |
| `exp1__rag__train-squad__test-squad__bm25` | 62 / 500 | 27 | 0 | 4 | 15 | 2 | 14 |
| `exp1__rag__train-squad__test-covidqa__bm25` | 219 / 539 | 67 | 0 | 3 | 20 | 94 | 35 |
| `exp1__agent__train-squad__test-squad__bm25` | 114 / 500 | 29 | 31 | 5 | 22 | 7 | 20 |
| `exp1__agent__train-squad__test-covidqa__bm25` | 242 / 539 | 68 | 27 | 3 | 24 | 88 | 32 |
| `exp1__extractive__train-squad__test-squad__bedrock_kb` | 147 / 500 | 59 | 0 | 12 | 21 | 11 | 44 |
| `exp1__extractive__train-squad__test-covidqa__bedrock_kb` | 326 / 539 | 160 | 0 | 3 | 10 | 123 | 30 |
| `exp1__rag__train-squad__test-squad__bedrock_kb` | 90 / 500 | 55 | 0 | 2 | 13 | 1 | 19 |
| `exp1__rag__train-squad__test-covidqa__bedrock_kb` | 280 / 539 | 157 | 0 | 2 | 16 | 75 | 30 |
| `exp1__agent__train-squad__test-squad__bedrock_kb` | 122 / 500 | 47 | 28 | 7 | 16 | 4 | 20 |
| `exp1__agent__train-squad__test-covidqa__bedrock_kb` | 296 / 539 | 154 | 26 | 2 | 18 | 71 | 25 |

## D. By question type, Experiment 1 RAG with BM25 (BERTScore F1, n in brackets)

| Question type | SQuAD | COVID-QA |
|---|---|---|
| how | 81.9 (58) | 53.2 (89) |
| other | 86.9 (4) | 41.5 (7) |
| what | 84.4 (285) | 53.9 (371) |
| when | 97.7 (34) | 52.9 (13) |
| where | 87.6 (23) | 31.1 (16) |
| which | 83.1 (33) | 57.0 (19) |
| who | 92.4 (56) | 67.5 (5) |
| why | 84.2 (7) | 61.1 (19) |

Small groups (n under about 30) are noisy.

## E. Agent behaviour (Experiment 1)

The agent stops after 8 tool calls and then answers "I don't know" (limit hit). Its `retrieval_hit` counts every chunk it saw over all of its searches, so it is not comparable with the single-search systems.

| Run | n | limit hit | abstained (any reason) | tool-call errors | gold chunk seen, among limit hits | BERTScore all | BERTScore without limit hits |
|---|---|---|---|---|---|---|---|
| `exp1__agent__train-squad__test-squad__bm25` | 500 | 36 (7.2%) | 44 (8.8%) | 0 | 27 of 36 | 77.3 | 82.9 (n=464) |
| `exp1__agent__train-squad__test-covidqa__bm25` | 539 | 42 (7.8%) | 46 (8.5%) | 1 | 24 of 42 | 46.8 | 51.4 (n=497) |
| `exp1__agent__train-squad__test-squad__bedrock_kb` | 500 | 40 (8.0%) | 48 (9.6%) | 0 | 24 of 40 | 74.9 | 80.8 (n=460) |
| `exp1__agent__train-squad__test-covidqa__bedrock_kb` | 539 | 66 (12.2%) | 87 (16.1%) | 0 | 20 of 66 | 37.6 | 44.6 (n=473) |
