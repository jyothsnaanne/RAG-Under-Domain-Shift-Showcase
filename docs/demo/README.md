# Demo evidence (B9, 2026-11-22)

Produced by `scripts/demo_check.py` and `scripts/export_demo_metrics.py` against the deployed stack
(us-east-2, Nova Lite, Knowledge Base retrieval). No API key or account secret is stored in these files.

| File | What it shows |
|---|---|
| `api_rag_vs_evaluation.json` | 10 test questions (5 SQuAD, 5 COVID-QA) sent to `POST /ask` with `system=rag`, next to the answer the evaluated RAG system gave for the same question (second deployment) |
| `api_agent_transcript.json` | 6 questions sent with `system=agent` (AgentCore Runtime): answer, supporting chunk, grounding check, tool calls, cost, seconds (second deployment) |
| `cloudwatch_metrics.json`, `cloudwatch_metrics.png` | Latency, tokens and cost per system as recorded by the CloudWatch metrics the dashboard uses (**first deployment**; the stack was torn down and rebuilt afterwards) |

## What the check found
- **The demo matches the evaluated system closely, not exactly.** The two JSON transcripts in this folder come from the
  **second deployment** (2026-11-22, a rebuilt stack and index): 7 of 10 API RAG answers equal the saved evaluation answers
  after normalisation, and 3 differ (a longer wording of the same answer, a differently worded long answer, and one answer
  that says "high" where the saved one says "low"). The **first deployment** gave 9 of 10 (that transcript was overwritten by
  this run). Before the few-shot fix the API ran without the three examples (the stack never set `FEW_SHOT_EXAMPLES`) and
  gave clearly different answers, for example "31 kb" instead of "30,847 nucleotides". Run-to-run variation of the model and
  of the approximate vector search explains differences like these; it has not been measured separately.
- **The agent works through the public API:** in the second deployment 6 of 6 calls returned HTTP 200, 4 were grounded and
  1 reached the 8-call limit (the first deployment: 5 grounded, none at the limit).
- **Agent metrics were missing until this check.** `emit_metrics` printed only inside Lambda, so nothing from the AgentCore
  container reached CloudWatch. Fixed by deploying the agent with `RDS_EMF_STDOUT=1`. CloudWatch shows 5 agent data
  points for the 6 calls, so one had not arrived (or was not extracted) when the export ran.

## Measured in the check (small sample, not a benchmark)
| System | Calls in CloudWatch | Avg latency | Avg input tokens | Avg cost per question |
|---|---|---|---|---|
| RAG (Lambda) | 11 | 0.55 s | 1,888 | USD 0.00012 |
| Agent (AgentCore) | 5 | 4.2 s | 8,958 | USD 0.00063 |

These agree with the full evaluation (about 1 s and USD 0.0001 for RAG, 3.4-4.4 s and USD 0.0008 for the agent).
Cost is computed from the repo's price table, which has not been checked against the AWS pricing page.
