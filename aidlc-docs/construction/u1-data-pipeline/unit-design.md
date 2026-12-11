# U1 Data pipeline

**Stages:** 3.1 Functional Design · 3.2–3.3 NFR · 3.5 Code Generation · **Traces to:** FR-1, FR-2, FR-3 · US-1

## Functional design
- **Entities:** `Document(doc_id, domain, split, title, text)`, `Chunk(chunk_id, doc_id, start, end, text)`, `Question(qid, doc_id, question, answers, answer_starts, qtype, gold_chunk_ids)`.
- **Rules:** COVID-QA is split by article (80/20, seed 42), and the code asserts there is no overlap. The SQuAD test set is a stratified 500-question sample of the dev set, using largest-remainder allocation by question type. Chunks are 200 words with a 50-word overlap and exact character offsets. A chunk is *gold* if it contains a full answer span.

## Non-functional design
Stdlib-only, so the same module runs locally and in the AWS Glue Python-shell job (`infra/glue/etl_job.py`). It is deterministic: re-running gives byte-identical output.

## Code
`src/rds/data/etl.py`, `src/rds/data/io.py`, `infra/glue/etl_job.py`

## Tests
`tests/test_pipeline.py`: question typing, chunk offsets and overlap, gold-chunk linking, stratified sampling.
