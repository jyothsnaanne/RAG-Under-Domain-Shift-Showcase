# U2 Retrieval

**Stages:** 3.1 Functional Design · 3.2–3.3 NFR · 3.5 Code Generation · **Traces to:** FR-4 · US-2

## Functional design
- **Interface:** `Retriever.search(query, k) -> list[Passage]`. BM25 (`rank_bm25`, stopword-filtered) and the Bedrock Knowledge Base return the **same chunk IDs** (ADR-003).
- **Rules:** Knowledge Base queries are filtered by the `domain` and `split` metadata. Each chunk is one S3 object with a `.metadata.json` sidecar, and the chunking strategy is NONE.

## Non-functional design
BM25 indexes 2,229 / 778 chunks in under 1 s. Knowledge Base retrieval is pay-per-query on S3 Vectors (ADR-001).

## Code
`src/rds/retrieval/{base,bm25,bedrock_kb}.py`, `scripts/run_retrieval_eval.py`

## Tests
BM25 ranking, KB filter construction and ID mapping (fake client), S3 object layout.
