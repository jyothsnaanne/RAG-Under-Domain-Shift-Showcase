# Architecture decision records

**Stage:** 2.6 Domain Design

## ADR-001: Vector store is Amazon S3 Vectors, not OpenSearch Serverless
- **Context:** OpenSearch Serverless bills by the hour even when idle, which was the biggest risk named in the proposal.
- **Decision:** Back the Bedrock Knowledge Base with S3 Vectors (pay per request and storage). Use one index per domain.
- **Consequence:** Retrieval latency is higher than with OpenSearch, which is acceptable for batch evaluation. Cost risk is mostly removed.

## ADR-002: The agent is built with Strands Agents and hosted on Bedrock AgentCore Runtime
- **Context:** Goal FR-7 needs tool use and a self-check loop. Bedrock Agents (classic) hides the loop, which makes it hard to evaluate.
- **Decision:** Write the agent in code with Strands Agents (`@tool` functions + `BedrockModel`) and deploy it to AgentCore Runtime with `BedrockAgentCoreApp`.
- **Consequence:** The loop is visible and testable offline. The same code runs locally and on AgentCore.

## ADR-003: Retrieval is shared; only the answering step differs between systems
- **Context:** A fair comparison needs both systems to see the same evidence.
- **Decision:** In the controlled experiments, both systems use the same retriever and k=5. The vector retriever is a separate retrieval ablation.
- **Consequence:** Differences in scores come from the answering method, not from retrieval luck.

## ADR-004: The reader is trained with a SageMaker-compatible script and evaluated with batch inference
- **Context:** Real-time endpoints bill hourly.
- **Decision:** `train_reader.py` follows the SageMaker training-job contract (`SM_MODEL_DIR`, `SM_CHANNEL_*`) and also runs locally. Evaluation runs locally or as a batch job. A serverless endpoint is used only for the demo API.
- **Consequence:** One script serves both Experiment 1 and Experiment 2 (US-5).

## ADR-005: Main metric is BERTScore F1, with EM/F1 and recall@k as diagnostics
- **Context:** Generative answers paraphrase. COVID-QA answers are long (about 12 words on average).
- **Decision:** Report all four. BERTScore uses `roberta-large` with baseline rescaling, as is standard.
- **Consequence:** The scores are comparable with published SQuAD numbers and robust to paraphrase.

## ADR-006: The project follows the AWS AI-DLC methodology
- **Decision:** Track work as Units and Bolts. Each phase ends with a human approval gate recorded in `audit.md`.
- **Consequence:** Every design choice can be traced from intent → requirement → story → unit → code → test.

## ADR-007: Deploy to us-east-2, not us-east-1
- **Context:** The AWS account sits in an AWS Organization whose service control policy denies CloudFormation, S3 Vectors, Bedrock Knowledge Bases, Glue and Lambda in us-east-1 and us-west-2 but allows them in us-east-2 (the three Regions checked on 2026-11-20 with read-only calls; the CDK bootstrap in us-east-1 failed with an explicit SCP deny). Bedrock model access (Titan Text Embeddings V2, Nova Lite) is authorized in us-east-2.
- **Decision:** Deploy the stack with `-c region=us-east-2` and pass `--region us-east-2` (or `AWS_DEFAULT_REGION=us-east-2`) to the scripts. No code change: `infra/app.py` already reads the `region` context. The budget alert is lowered to USD 1 (`-c budgetUsd=1`) at the owner's request to keep the project close to zero cost.
- **Consequence:** Prices are the us-east-2 ones. The `us.` cross-Region inference profile for Nova Lite may route calls to other US Regions; checked in B5 (2026-11-21): calls through the `us.` profile work in this account.

## ADR-008: The agent is limited and made robust in code, not only in its prompt
- **Context:** In the B6 trial (2026-11-21) one SQuAD question whose passage retrieval missed made the agent search 86 times (87 tool calls, 3.6M input tokens, USD 0.22), although its prompt allows one reformulated retry. Across the full runs Bedrock also returned temporary errors (`modelStreamErrorException`, `ModelErrorException`) and one answer exceeded the output limit; each stopped a run.
- **Decision:** `QAAgent` cancels itself after 8 tool calls (answer becomes "I don't know", `tool_limit_hit` is recorded), retries temporary Bedrock errors up to 3 attempts, abstains on `max_tokens` without retry, and records any error in the result. Other errors (access, throttling, bugs) are not caught, so they stop a run.
- **Consequence:** A runaway question costs at most about USD 0.005. The cap is a trade-off: it turned 7-12% of questions into abstentions, and in most of those the gold chunk had already been retrieved (findings section 7), so it lowers the agent's score. The value 8 was chosen after the trial, not tuned; raising it or tightening the prompt is an untested follow-up.
