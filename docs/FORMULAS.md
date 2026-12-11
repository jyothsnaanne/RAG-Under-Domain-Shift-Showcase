# Formulas and rules used in this project

Author: Jyothsna Anne

Every formula the project uses, with a worked example that was computed by running the project's own code on 2026-11-22. The formulas and explanations are written from the code; every number in the worked examples is produced by `scripts/generate_formulas_doc.py`, not typed by hand.

## 1. Data preparation

### 1.1 Chunking

Each document is cut into chunks of `max_words` words that overlap by `overlap_words` words, so a chunk starts every `step = max_words - overlap_words` words. Defaults: 200 and 50, so step = 150. Chunk *k* covers words `[150k, 150k + 200)`; the last chunk stops at the end of the document.

**Code:** `src/rds/data/etl.py`, `chunk_document`

**Worked example** (a 500-word document, words named w0 to w499): step = 200 - 50 = 150, so 3 chunks:

| chunk | words | length |
|---|---|---|
| 0 | 0 to 199 | 200 |
| 1 | 150 to 349 | 200 |
| 2 | 300 to 499 | 200 |

### 1.2 Gold chunk (which chunk contains the reference answer)

A chunk is *gold* for a question if it fully contains the reference answer span: `chunk.start <= answer_start` and `answer_start + len(answer) <= chunk.end` (character offsets).

**Code:** `src/rds/data/etl.py`, `link_gold_chunks`

**Worked example** (same document; chunk 0 holds w0 to w199, chunk 1 holds w150 to w349):

| reference answer | gold chunks |
|---|---|
| answer inside the overlap (w180 to w184) | 0, 1 |
| answer crossing a chunk edge (w195 to w204) | 1 |

### 1.3 Question type

The question type is the first wh-word found in the question (`what, which, who, whose, when, where, why, how`; `whom` and `whose` count as `who`), otherwise `other`.

**Code:** `src/rds/data/etl.py`, `question_type`

| question | type |
|---|---|
| Which receptor does the virus use? | which |
| The treaty was signed by whom? | who |
| Mother-to-child transmission is the main cause of what? | what |
| Name the capital. | other |

### 1.4 Stratified test sample (largest-remainder allocation)

To draw *n* questions while keeping the mix of question types: group size `g_t`, total `N`; exact share `e_t = n * g_t / N`; give each type `floor(e_t)`; hand the remaining `n - sum(floor)` questions to the types with the largest fractional part `e_t - floor(e_t)`; then sample that many questions per type with a fixed seed (42).

**Code:** `src/rds/data/etl.py`, `stratified_sample`

**Worked example** (n = 10 from N = 100):

| type | group size | exact share | floor | sampled |
|---|---|---|---|---|
| what | 47 | 4.70 | 4 | 5 |
| who | 33 | 3.30 | 3 | 3 |
| how | 20 | 2.00 | 2 | 2 |

The single leftover question goes to `what` (largest fractional part, .70).

## 2. Retrieval

### 2.1 Tokenising

Lower-case, keep runs of `a-z` and `0-9`, drop a fixed stop-word list (`the, a, of, what, how, ...`).

**Code:** `src/rds/retrieval/bm25.py`, `tokenize`

`tokenize("What caused the plague in Europe?")` returns `['caused', 'plague', 'europe']`.

### 2.2 BM25 (Okapi) score

For a query `Q` and a chunk `D`:

```
score(D, Q) = sum over query tokens q of  IDF(q) * f(q, D) * (k1 + 1) / ( f(q, D) + k1 * (1 - b + b * |D| / avgdl) )
IDF(q)      = ln( (N - n(q) + 0.5) / (n(q) + 0.5) )          if negative, replaced by  epsilon * average IDF
```

`f(q, D)` = times `q` occurs in `D`; `|D|` = tokens in `D`; `avgdl` = average chunk length; `N` = number of chunks; `n(q)` = chunks containing `q`. Parameters: `k1 = 1.5`, `b = 0.75`, `epsilon = 0.25` (library defaults, as used in the code).

**Code:** `src/rds/retrieval/bm25.py`, `BM25Retriever` (library `rank_bm25.BM25Okapi`)

**Worked example.** Three chunks, query tokens `['caused', 'plague', 'europe']`; N = 3, average length = 5.67 tokens, average IDF = 0.375.

| query token | chunks containing it | IDF used |
|---|---|---|
| caused | 0 | 0.000 |
| plague | 2 | 0.094 |
| europe | 1 | 0.511 |

`caused` is in no chunk, so it adds nothing to any score.

`plague` occurs in 2 of 3 chunks, so its raw IDF `ln(1.5/2.5) = -0.511` is negative and is replaced by `0.25 * average IDF`. Scores (computed by hand with the formula above, and equal to the library's output):

| chunk | by the formula | by the library |
|---|---|---|
| c0 | 0.5889 | 0.5889 |
| c1 | 0.0000 | 0.0000 |
| c2 | 0.0912 | 0.0912 |

### 2.3 Recall@k

```
recall@k = (1 / N) * sum over questions of  1[ top-k retrieved chunks contain at least one gold chunk ]
```

**Code:** `src/rds/retrieval/base.py`, `recall_at_k`; `scripts/run_retrieval_eval.py`

| k | gold chunk c#1 in the top k? |
|---|---|
| 1 | False |
| 2 | True |

**Measured with BM25:** recall@5 = 92.4% on 500 SQuAD questions and 87.0% on 539 COVID-QA questions.

## 3. Scoring an answer

### 3.1 Normalisation, exact match and token F1 (SQuAD style)

`normalize` lower-cases, removes punctuation, removes the articles `a, an, the`, and collapses spaces. Exact match is 1 if the normalised texts are equal. Token F1 compares the bags of words:

```
P = common / len(prediction)     R = common / len(reference)     F1 = 2 * P * R / (P + R)
```

`common` counts shared words with multiplicity. With several reference answers the best one is used.

**Code:** `src/rds/evaluation/metrics.py`, `normalize`, `exact_match`, `token_f1`

**Worked example:**

| prediction | reference | normalised prediction | common words | token F1 | exact match |
|---|---|---|---|---|---|
| The usual dose is 10 mg daily | 10 mg | usual dose is 10 mg daily | 2 | 0.500 | 0 |
| 20 mg | 10 mg | 20 mg | 1 | 0.500 | 0 |
| 10 mg | 10 mg | 10 mg | 2 | 1.000 | 1 |

Note that the wrong number in `20 mg` still earns a token F1 of 0.5, because the word `mg` matches.

### 3.2 BERTScore F1 (the main metric)

Every token of the prediction and of the reference gets a contextual embedding from `roberta-large` (layer 17). With cosine similarity `cos`:

```
P = (1 / |pred tokens|) * sum over pred tokens x of  max over ref tokens y of cos(x, y)
R = (1 / |ref tokens|)  * sum over ref tokens y of  max over pred tokens x of cos(x, y)
F = 2 * P * R / (P + R)
rescaled F = (F - b) / (1 - b)          b = the baseline F for this model, measured on unrelated sentence pairs
```

Rescaling makes 0 mean "as similar as a random pair" and 100 mean identical (scores can go below 0). With several references the best-matching one is used. Scores in this project are on the 0 to 100 scale.

**Code:** `src/rds/evaluation/metrics.py`, `bertscore_f1` (library `bert-score`)

**Worked example** (baseline b = 0.8312 for roberta-large, English):

| prediction | reference | P | R | F | (F - b) / (1 - b) | BERTScore used (x100) |
|---|---|---|---|---|---|---|
| 10 mg | 10 mg | 1.000 | 1.000 | 1.000 | 1.000 | 100.0 |
| The usual dose is 10 mg daily | 10 mg | 0.880 | 0.923 | 0.901 | 0.414 | 41.4 |
| 20 mg | 10 mg | 0.984 | 0.984 | 0.984 | 0.905 | 90.5 |
| a different drug entirely | 10 mg | 0.834 | 0.867 | 0.850 | 0.113 | 11.3 |

The two right-hand columns agree (the library applies exactly this rescaling). The wrong number `20 mg` still scores high, which is the weakness the error analysis looks for (section 7.3).

## 4. The non-generative system

### 4.1 Lexical baseline (no training)

```
overlap(sentence) = | tokens(question) intersect tokens(sentence) |  -  0.01 * rank of its passage
```

It returns the sentence with the highest overlap among the 5 retrieved passages (the rank term breaks ties in favour of higher-ranked passages).

**Code:** `src/rds/reader/lexical.py`

**Worked example:** question tokens = `['describing', 'holidays', 'long', 'poem', 'poet', 'religious', 'roman', 'wrote']`; the winning sentence is "Ovid wrote a long poem describing Roman religious holidays." with score 6.99 (7 shared tokens, minus 0.01 for rank 1).

### 4.2 Extractive reader: training loss

A DistilBERT with a span head gives, for every token, a start logit and an end logit. With the true start position `s*` and end position `e*`:

```
L = ( CE(softmax(start logits), s*) + CE(softmax(end logits), e*) ) / 2          CE(p, y) = -ln p[y]
```

**Code:** `src/rds/reader/train_reader.py` (Hugging Face `AutoModelForQuestionAnswering`, `Trainer`)

**Worked example** (4 tokens, true span = token 1 to token 2): start loss = 0.3524, end loss = 0.3835, L = 0.3680.

### 4.3 Training schedule

```
steps per epoch = ceil(windows / batch size)      total steps T = steps per epoch * epochs      warm-up W = int(0.1 * T)
learning rate(t) = 3e-5 * t / W                   for t < W
learning rate(t) = 3e-5 * (T - t) / (T - W)       for t >= W      (linear decay to 0)
```

Long documents are cut into windows of 384 tokens with a stride of 128; a window without the answer is labelled with the first token, and only 10% of those "empty" windows are kept (`negative_keep = 0.1`).

**Code:** `src/rds/reader/train_reader.py`, `tokenize_for_training`, `downsample_negatives`, `main`

**Worked example** (from the two trained readers' saved settings):

| domain | questions | windows | batch | epochs | steps / epoch | T | W | lr at W/2 | lr halfway through the decay |
|---|---|---|---|---|---|---|---|---|---|
| squad | 87,599 | 87,855 | 16 | 2.0 | 5,491 | 10,982 | 1,098 | 1.50e-05 | 1.50e-05 |
| covidqa | 1,480 | 6,262 | 16 | 4.0 | 392 | 1,568 | 156 | 1.50e-05 | 1.50e-05 |

### 4.4 Choosing the answer span at prediction time

For each retrieved passage (cut into windows if long) every span `(i, j)` with `i <= j < i + 64` tokens gets `score = start_logit[i] + end_logit[j]`. The best span over all windows and all 5 passages is returned, with its score as the confidence.

**Code:** `src/rds/reader/extractive.py`, `LocalReader._best_span`

**Worked example** (a SQuAD test question, answer "kinetic friction" from chunk `squad:Force_17#0`): start logit = 6.78, end logit = 7.05, score = 6.78 + 7.05 = 13.83, which is the reader's reported confidence (13.83).

## 5. The generative system and the agent

### 5.1 Cost of one answer

```
cost (USD) = input_tokens / 1000 * price_in + output_tokens / 1000 * price_out
```

Price table used in the code, USD per 1,000 tokens (input, output): Amazon Nova Lite = (6e-05, 0.00024). These are the project's price assumptions and were not re-checked against the AWS price list.

**Code:** `src/rds/generative/bedrock_rag.py`, `PRICE_PER_1K`, `BedrockRAG.generate`

**Worked example** (one recorded COVID-QA answer): 2,480 input tokens and 22 output tokens give 2,480/1000 x 6e-05 + 22/1000 x 0.00024 = USD 0.000154; the run recorded USD 0.000154.

### 5.2 Grounding score (the agent's check)

```
grounding(answer, passage) = | content words of the answer that appear in the passage | / | content words of the answer |
```

"Content words" use the BM25 tokenizer (stop words removed). The agent's code replaces any answer whose cited passage scores below 0.8 with "I don't know", and the check also fails if the cited chunk was never retrieved.

**Code:** `src/rds/agent/tools.py`, `grounding_score`; `src/rds/agent/qa_agent.py` (threshold 0.8)

**Worked example** (passage: "Mother-to-child transmission (MTCT) is the main cause of HIV-1 infection in children worldwide."):

| answer | grounding score | agent action |
|---|---|---|
| Mother-to-child transmission | 1.00 | keep |
| contaminated blood transfusions | 0.00 | replace with I don't know |
| mother-to-child transmission of HIV-2 | 0.80 | keep |

The check is a word-overlap test, so it catches an answer that is not in the passage, but not every wrong detail: `HIV-2` passes here because only the single word `2` is missing (4 of 5 content words are present, exactly 0.80). It is a guardrail, not a proof of correctness.

### 5.3 Limits on the agent

A question may use at most `max_tool_calls = 8` tool calls; the 9th request cancels the run and the answer becomes "I don't know". A temporary Bedrock error is retried up to 3 attempts in total.

**Code:** `src/rds/agent/qa_agent.py`, `QAAgent`, `TRANSIENT_ERROR_CODES`

## 6. Statistics

### 6.1 Mean with a 95% bootstrap interval

Resample the test questions with replacement 10,000 times (seed 42), take the mean of each resample, and report the 2.5th and 97.5th percentiles of those means.

**Code:** `src/rds/evaluation/analysis.py`, `mean_ci`

**Worked example** (8 scores [80, 60, 90, 70, 100, 40, 85, 55]): mean = 72.50, 95% interval [59.38, 85.00].

### 6.2 Difference between two systems on the same questions (paired)

```
diff = mean(a_i - b_i)      bootstrap the per-question differences; interval = 2.5th and 97.5th percentiles
p = 2 * min( share of resampled means <= 0 , share of resampled means >= 0 )     significant if the interval excludes 0
```

**Code:** `src/rds/evaluation/analysis.py`, `paired_bootstrap`

**Worked example** (system a = [90, 70, 85, 60, 95, 75, 80, 65], system b = [80, 70, 75, 55, 90, 70, 70, 60]): mean difference = 6.25, interval [3.75, 8.12], p < 0.0001 (no resampled mean was at or below 0), significant = True.

### 6.3 How much more one system loses in domain B (difference in drops)

```
drop_system = mean(score in A) - mean(score in B)          difference = drop_non-generative - drop_generative
```

The four test sets contain different questions, so each is resampled independently (10,000 times, seed 42) and the interval is the 2.5th to 97.5th percentile of the resampled difference. The relative drop is `drop / mean score in A`.

**Code:** `src/rds/evaluation/assignment.py`, `drop_difference`

**Worked example (the real results, BM25 retrieval, BERTScore):** non-generative 75.2 in A and 35.9 in B (drop 39.3, 52% of A); generative 86.0 and 56.1 (drop 29.9, 35% of A); difference in drops = 9.3, interval [3.0, 15.8].

## 7. Error analysis rules

### 7.1 Right or wrong, and the four groups

A system is *right* on a question when its BERTScore is at least the cutoff, **60**. Each question goes to one group: both right, only the non-generative system right, only the generative system right, or both wrong.

**Code:** `src/rds/evaluation/assignment.py`, `sort_into_groups`

| non-generative BERTScore | generative BERTScore | group |
|---|---|---|
| 90 | 90 | both right |
| 90 | 10 | only non-generative right |
| 10 | 90 | only generative right |
| 59.9 | 60 | only generative right (59.9 is just under the cutoff) |
| 10 | 10 | both wrong |

### 7.2 Kind of error (checked in this order, one label per wrong answer)

1. **retrieval missed**: the gold chunk is not among the 5 retrieved. 2. **abstained**: the answer is "I don't know". 3. **too long**: more words than 2 x the reference. 4. **too short**: fewer words than 0.5 x the reference. 5. **other wrong**.

**Code:** `src/rds/evaluation/assignment.py`, `error_kind`

| case | BERTScore | label |
|---|---|---|
| gold chunk not retrieved | 5 | retrieval missed |
| I don't know | 0 | abstained |
| 12 words against a 2-word reference | 20 | too long |
| 1 word against an 8-word reference | 20 | too short |
| 20 mg against 10 mg | 40 | other wrong |
| 10 mg against 10 mg | 99 | right |

### 7.3 A wrong answer that BERTScore likes

An answer is flagged when `BERTScore >= cutoff` and `token F1 <= 0.5`. It is marked `numbers_differ` when both texts contain numbers and the sets of numbers are not equal (commas removed). The list needs a human read: some flagged answers are correct but shorter or reworded.

**Code:** `src/rds/evaluation/assignment.py`, `high_but_wrong`

| answer | reference | BERTScore | token F1 | numbers differ |
|---|---|---|---|---|
| 20 mg | 10 mg | 86 | 0.5 | True |
| the usual dose | a daily dose of 10 mg | 70 | 0.29 | False |

`10 mg` against `10 mg` is not flagged: it is right.
