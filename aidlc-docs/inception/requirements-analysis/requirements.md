# Requirements

**Stage:** 2.3 Requirements Analysis · **Status:** Approved (see `../../audit.md`)

## Functional requirements

| ID | Requirement | Unit |
|---|---|---|
| FR-1 | Convert SQuAD v1.1 and COVID-QA into one schema (`documents.jsonl`, `questions.jsonl`, `chunks.jsonl`) with deterministic splits | U1 |
| FR-2 | Split COVID-QA by **article** (80/20, seed 42) so no test article appears in training | U1 |
| FR-3 | Draw a stratified 500-question sample from the SQuAD dev set, stratified by question type | U1 |
| FR-4 | Retrieve the top-k chunks for a question with BM25 (local) and with a Bedrock Knowledge Base (vector) | U2 |
| FR-5 | Fine-tune one extractive reader architecture on a chosen training set (SQuAD or COVID-QA) | U3 |
| FR-6 | Generate a short, grounded answer with a Bedrock LLM from retrieved chunks, or "I don't know" | U4 |
| FR-7 | Agent: choose the collection, retrieve, answer, check that the answer is supported by the evidence, and retry once with a reformulated query if it is not | U5 |
| FR-8 | Score predictions with BERTScore F1, exact match, token F1 and retrieval recall@k | U6 |
| FR-9 | Run Experiment 1 (train A → test A, B) and Experiment 2 (reader trained on A vs. B → test B) from one command | U6 |
| FR-10 | Expose `POST /ask {question, system, domain}` through API Gateway → Lambda | U7 |

## Non-functional requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-1 | Reproducibility | Fixed seeds; every result file records the git commit, model ID and config |
| NFR-2 | Cost | Pay-per-use only: S3 Vectors (not an always-on vector DB), serverless or batch inference, AWS Budget alarm at USD 25 |
| NFR-3 | Security | Least-privilege IAM role per component; no long-lived keys; S3 buckets block public access and enforce TLS and encryption |
| NFR-4 | Observability | Log latency, input/output tokens and estimated cost for every question to CloudWatch (EMF metrics) |
| NFR-5 | Testability | Every unit runs its tests offline (AWS clients are injected and faked in tests) |
| NFR-6 | Teardown | `cdk destroy` removes all billable resources |

## Acceptance criteria (Experiment level)

- The results table contains BERTScore F1, EM and F1 for both systems on both domains, plus Experiment 2.
- Each generative error is labelled `retrieval_miss` or `answer_error` using recall@k.
