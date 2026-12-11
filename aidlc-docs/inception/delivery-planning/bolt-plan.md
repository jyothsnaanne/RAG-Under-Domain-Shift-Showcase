# Bolt plan

**Stage:** 2.9 Delivery Planning. A *bolt* is a short, time-boxed build cycle (hours to a day) that ends with working, tested code and a human review.

| Bolt | Week | Units | Outcome | Status |
|---|---|---|---|---|
| B1 | 1 | U1 | ETL to unified schema; splits match the proposal | Done |
| B2 | 1 | U2 | BM25 retrieval + recall@5 baseline on both domains | Done (results in `results/retrieval_bm25.json`) |
| B3 | 1 | U3 | Reader fine-tuned on SQuAD (local GPU or Colab, or SageMaker) | Code done, **needs your run** |
| B4 | 2 | U7 (part) | `cdk deploy`: S3, S3 Vectors, Knowledge Base, IAM, budget | Code done, **needs your AWS account** |
| B5 | 2 | U4 | Bedrock RAG answers on both test sets | Code done, **needs your run** |
| B6 | 2 | U5 | Strands agent with a grounding check, deployed to AgentCore | Code done, **needs your run** |
| B7 | 3 | U3, U6 | Experiment 2: reader re-trained on COVID-QA | Code done, **needs your run** |
| B8 | 3 | U6 | Full results table + error analysis | Needs B3–B7 |
| B9 | 3 | U7 | Lambda + API Gateway demo, CloudWatch dashboard, `cdk destroy` | Code done, **needs your AWS account** |

## Risks and sequencing rationale

| Risk | Mitigation |
|---|---|
| Bedrock model access not enabled in the account | Turn on model access on day 1 of week 2 (B4) |
| Cost overrun | S3 Vectors (ADR-001), no real-time endpoints for evaluation, USD 25 budget alarm |
| LLM evaluation is slow | Throttled runs with on-disk caching; reruns skip finished questions |
| No GPU for reader training | Colab T4 runs about 1 epoch of SQuAD in ~1 h; SageMaker `ml.g5.xlarge` spot as a fallback |
