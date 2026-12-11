# Units of work

**Stage:** 2.7 Units Generation

| Unit | Name | Code | Stories | Depends on |
|---|---|---|---|---|
| U1 | Data pipeline | `src/rds/data/`, `infra/glue/` | US-1 | — |
| U2 | Retrieval | `src/rds/retrieval/` | US-2 | U1 |
| U3 | Extractive reader (ML) | `src/rds/reader/` | US-5 | U1 |
| U4 | Generative RAG | `src/rds/generative/` | US-3, US-4 | U2 |
| U5 | QA agent | `src/rds/agent/` | US-3, US-4 | U2, U4 |
| U6 | Evaluation | `src/rds/evaluation/`, `scripts/run_experiments.py` | US-2, US-5 | U2, U3, U4, U5 |
| U7 | Platform & ops | `infra/`, `lambda/`, `.github/workflows/` | US-6, US-7 | U1–U5 |

## Dependency graph

```mermaid
graph LR
  U1[U1 Data] --> U2[U2 Retrieval]
  U1 --> U3[U3 Reader]
  U2 --> U4[U4 Generative RAG]
  U2 --> U5[U5 Agent]
  U4 --> U5
  U2 --> U6[U6 Evaluation]
  U3 --> U6
  U4 --> U6
  U5 --> U6
  U5 --> U7[U7 Platform]
```
