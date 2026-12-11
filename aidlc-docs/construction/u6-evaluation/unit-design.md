# U6 Evaluation

**Stages:** 3.1 Functional Design · 3.2–3.3 NFR · 3.5 Code Generation · **Traces to:** FR-8, FR-9 · US-2, US-5

## Functional design
- **Design as data:** `plan()` builds the run list for Experiment 1 (train A → test A, B) and Experiment 2 (same model, train A vs. B → test B). A unit test enforces the course rule that domain B is unseen in Experiment 1.
- **Metrics:** EM, token F1 (official SQuAD normalisation), BERTScore F1 (roberta-large, rescaled), recall@5, abstention rate, average answer length.
- **Error analysis:** a wrong answer (F1 < 0.5) is labelled `retrieval_miss` or `answer_error`.

## Non-functional design
Predictions are appended per question and resumed on restart. Results record the git commit, retriever and model ID (NFR-1).

## Code
`src/rds/evaluation/{metrics,runner}.py`, `scripts/run_experiments.py`

## Tests
Metrics, plan correctness, resumability, error attribution.
