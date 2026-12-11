# Intent: Does RAG survive a domain shift?

**Phase:** Ideation (1.1 Intent Capture, 1.4 Scope Definition)
**Status:** Approved by project owner (see `../audit.md`)

## Intent statement

Build and compare two question-answering systems: a non-generative extractive pipeline and an
agentic, generative RAG system on Amazon Bedrock. Measure how much accuracy each one loses when
it moves from general text (Wikipedia, SQuAD v1.1) to specialist text (COVID-19 research
papers, COVID-QA). Then measure how much of that loss comes back when the same model is
trained on the new domain.

## Why it matters

Enterprise assistants are usually built and tuned on general text, while the documents people
need answers from are specialised: longer, full of jargon, and phrased differently. A
measured domain-shift study shows which architecture degrades less and why. It traces each
error to retrieval or to answering.

## Scope

| In scope (MVP) | Out of scope |
|---|---|
| SQuAD v1.1 (domain A), COVID-QA (domain B) | Other datasets, multilingual QA |
| BM25 + extractive reader (non-generative) | Training an LLM from scratch |
| Bedrock RAG + Strands agent on AgentCore (generative) | Production UI |
| BERTScore F1 (primary), EM, token F1, recall@5 | Human evaluation at scale |
| Experiment 1: train on A, test on A and B | Unanswerable questions (SQuAD 2.0) |
| Experiment 2: same reader trained on A vs. B, tested on B | |
| IaC (CDK), API (Lambda + API Gateway), CloudWatch observability | Multi-region, HA |

## Success criteria

1. Both systems are evaluated with the same metric on both domains (course requirement).
2. Every result can be reproduced with one command from a fixed seed.
3. The whole AWS stack deploys and tears down with `cdk deploy` / `cdk destroy`.
4. AWS spend stays under USD 25 for the whole project (budget alarm in place).

## Constraints

- **Deadline:** final report due at end of semester (about 3 weeks after proposal approval).
- **Budget:** student account. Avoid always-on resources such as idle vector stores and real-time endpoints.
- **Course rule:** domain B must be new to both systems in Experiment 1.
