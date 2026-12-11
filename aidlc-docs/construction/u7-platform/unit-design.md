# U7 Platform & ops

**Stages:** 3.1 Functional Design · 3.2–3.3 NFR · 3.5 Code Generation · **Traces to:** FR-10, NFR-2–6 · US-6, US-7

## Functional design
- **IaC (AWS CDK, Python):** S3 data lake, Glue job, S3 Vectors bucket and index, Bedrock Knowledge Base and data source, IAM role per component, Lambda + API Gateway (API key, 2 req/s, 500/day), CloudWatch dashboard and alarm, AWS Budget (50/80/100% alerts), AgentCore execution role.
- **CI:** GitHub Actions runs lint, tests, the real ETL, the BM25 baseline and `cdk synth` on every push.

## Non-functional design
Nothing is retained on `cdk destroy` (enforced by a test). No wildcard Bedrock or S3 Vectors permissions (enforced by a test).

## Code
`infra/`, `src/rds/api/handler.py`, `.github/workflows/ci.yml`, `Makefile`, `docs/DEPLOYMENT.md`

## Tests
`tests/test_infra.py` (CDK assertions) and the API handler test.
