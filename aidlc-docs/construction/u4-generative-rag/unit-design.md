# U4 Generative RAG

**Stages:** 3.1 Functional Design · 3.2–3.3 NFR · 3.5 Code Generation · **Traces to:** FR-6 · US-3, US-4

## Functional design
- **Prompt v2:** grounding rules, extract-the-shortest-phrase instruction, explicit "I don't know", `<answer>/<source>` output tags, and 3 few-shot turns from the *training* split of the example domain.
- **Call:** Bedrock Converse API, temperature 0, max 200 tokens. The `source` index is mapped back to a chunk ID.

## Non-functional design
Every call emits EMF metrics (latency, tokens, cost) to CloudWatch. Cost uses a per-model price table.

## Code
`src/rds/generative/{prompts,bedrock_rag}.py`, `src/rds/observability.py`

## Tests
Answer/source parsing, message structure, cost arithmetic, source mapping (fake Bedrock client).
