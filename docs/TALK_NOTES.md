# Ninety-second talk: table and speaker notes

Every number below is copied from `results/analysis.md`, `results/findings.md` and `docs/DEMO_SCRIPT.md` (the saved study run). Say it in your own words; these are prompts, not a script. About 30 seconds per part.

## The table to show

| Task | Domain A | Domain B | Non-generative | Generative |
|---|---|---|---|---|
| Question answering | SQuAD (Wikipedia) | COVID-QA (COVID-19 papers) | BM25 + fine-tuned DistilBERT that picks an answer span | RAG: the same BM25 passages + 3 labelled examples from the same domain, answered by Amazon Nova Lite |

Results (BERTScore F1, each system trained or prompted on the domain it is tested on, BM25 top 5):

| System | Domain A (SQuAD) | Domain B (COVID-QA) | Drop |
|---|---|---|---|
| Non-generative (DistilBERT span) | 75.2 | 35.9 | 39.3 |
| Generative (Nova Lite RAG) | 86.0 | 56.1 | 29.9 |

## How the two systems relate (say this first)

- Same retrieval: both get the same top 5 BM25 passages for each question, and both are scored with the same metric on the same test questions. So any difference comes from the answering step, not from search.
- Same design in both domains: only the data changes.
- Difference in kind: the reader can only copy words out of a passage; Nova Lite writes the answer, so it can paraphrase and pull a fact out of a long passage.

## Part 1: what I did (30 s)
- Task: question answering, from Wikipedia (SQuAD, 500 test questions) to COVID-19 papers (COVID-QA, 539 test questions).
- Two systems, two domains, scored with BERTScore (it gives credit for "10 mg daily" vs "10 mg"; exact match would not).
- Headline: generative beat non-generative in both domains (86.0 vs 75.2; 56.1 vs 35.9), and it also dropped less (29.9 vs 39.3 points). The gap between those two drops is significant (`results/analysis.md`).

## Part 2: what was frustrating (30 s, spend the time here)
- Domain B was harder for both: retrieval alone falls from recall@5 92.4% to 87.0%, even though the COVID-QA collection is about 3 times smaller. Its chunks come from 29 long papers on similar topics, so many look alike.
- In 223 of 539 COVID-QA questions both systems were wrong, against 43 of 500 on Wikipedia.
- BERTScore misleads in both directions: a wrong year (2015 for 2009) scored 86, and "around 2.2" for a reference of "2.2" fell just under my cutoff of 60. This is why the error analysis reads examples instead of trusting the number.
- Retrieval vs reading: for each wrong answer, say whether the right passage was in the top 5 (retrieval miss) or the system misread it. Show one example of each on the demo page.
- Hypothesis, not a finding: specialist vocabulary and long, similar papers hurt a span-picker more than a model that already knows the words. Say "I think", not "I showed".

## Part 3: what I would do next time (30 s)
- Pick one that matches your own thinking. From the study: a retriever that handles the specialist words (the semantic Knowledge Base was worse than BM25 on both domains, so that isn't it by itself), or more COVID-19 training data to see how many examples close the gap (training on SQuAD then COVID-QA recovered 8.4 points for the reader).

## One example to have open on screen
- Demo page, Domain B: "At what temperatures was the assay completed?" The right passage was retrieved. The reader picks a span about Iceland; Nova Lite answers "32uC, 37uC, 42uC".

## Know these if someone asks
- Why BERTScore: the generative system answers in full sentences, so exact match would punish it.
- Cutoff: BERTScore at or above 60 counts as right.
- Caveat: the reader models were retrained on this Mac, and the generative answers were regenerated, so a live rerun differs from the saved study by a few points. Quote the saved numbers above.
