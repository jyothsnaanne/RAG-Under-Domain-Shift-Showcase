# RAG Under Domain Shift: showcase

**How much accuracy do question-answering systems lose when the documents change from Wikipedia to COVID-19 research papers, and how much does training on the new documents win back?**

Author: Jyothsna Anne · CMSC 516 (Natural Language Processing) final project, Fall 2026

This repository shows the write-up, slides and results of the project. **The source code is in a private repository and is available on request.**

I built two question-answering systems and tested each one on general text (SQuAD, Wikipedia paragraphs) and on specialist text (COVID-QA, COVID-19 papers). One system is **non-generative**: it finds the passage and picks the answer words out of it with a fine-tuned DistilBERT model. The other is **generative**: it gives the same passages and a few labelled examples to Amazon Nova Lite, which writes the answer. Both were scored with BERTScore on the same questions. I also built an agent that checks its own answer, a deployed AWS version, and two small web demos.

![Architecture](docs/images/architecture.png)

*Architecture: [PNG](docs/images/architecture.png) · [SVG](docs/images/architecture.svg).*

## Who uses it and what they see

| User | What they do | What they see |
|---|---|---|
| **Researcher / evaluator** (the person grading or reviewing the study) | Opens the final notebook | Results tables with confidence intervals, every test question sorted into four groups (both right, only one right, both wrong) with examples, and the error analysis |
| **Audience or end user** (someone watching a demo) | Opens a web page, picks a test question or types one | The retrieved passages, the non-generative answer, the generative answer, and for test questions the reference answer and BERTScore. A second page on AWS shows plain RAG next to the agent and the agent's steps |
| **Operator** (the person running it on AWS) | Deploys with one command, watches CloudWatch | Latency, tokens and cost per question for each system, plus a budget alert |

## Features

- Two systems built the same way in each domain: BM25 search over 200-word chunks, then either a **DistilBERT span reader** (non-generative) or **Nova Lite with 3 examples from the same domain** (generative).
- BERTScore F1 as the main metric, with exact match, token F1 and recall@5 alongside, and 95% bootstrap intervals.
- An error analysis that sorts every test question into four groups, says whether retrieval missed the passage or the model misread it, and finds wrong answers that BERTScore scores high.
- A **Strands agent** on Amazon Bedrock AgentCore Runtime with search, read and grounding-check tools, a code guardrail, a limit of 8 tool calls and retries.
- An AWS platform defined as code with CDK: S3, a Glue ETL job, a Bedrock Knowledge Base on S3 Vectors, Lambda, API Gateway with an API key, CloudWatch metrics and a budget.
- A comparison of BM25 against the Knowledge Base on identical chunks.
- Two web demos, 67 offline tests, and a notebook with its outputs saved.

## Results

All numbers were measured. BM25 retrieval, BERTScore F1 on a 0 to 100 scale, brackets are 95% bootstrap intervals over the test questions. Each system is built and tested **in each domain** (trained or prompted on that domain's training data).

| | SQuAD (500 questions) | COVID-QA (539 questions) | Drop |
|---|---|---|---|
| Non-generative (BM25 + DistilBERT) | 75.2 [72.1, 78.3] | 35.9 [32.3, 39.6] | 39.3 (52%) |
| Generative (BM25 + Nova Lite, 3-shot) | 86.0 [83.5, 88.4] | 56.1 [52.8, 59.4] | 29.9 (35%) |

The non-generative system loses 9.3 points more than the generative one (95% interval 3.0 to 15.8).

**Four groups** (an answer counts as right at BERTScore 60 or more):

| Group | SQuAD | COVID-QA |
|---|---|---|
| Both right | 316 | 142 |
| Only non-generative right | 38 | 39 |
| Only generative right | 103 | 135 |
| Both wrong | 43 | 223 |

- **Why the generative system's answers are wrong.** In COVID-QA, 262 generative answers were wrong. For 69 of them retrieval missed the right passage; for 193 the passage was retrieved and the answer was still wrong. In SQuAD it was 29 missed and 52 not.
- **BERTScore can be fooled.** It scored "2015" against the reference "2009" at 86 and "35 %" against "42 %" at 86. The notebook lists 16 such wrong-number answers (each system counted separately).
- **More data from the new domain helps, but not equally.** On COVID-QA the reader trained only on COVID-QA scored 35.9 (1,480 training questions are few); trained on SQuAD first and then COVID-QA it scored 52.4. Nova Lite with SQuAD examples scored 53.4 and with COVID-QA examples 56.1.
- **Retrieval.** BM25 beat the Bedrock Knowledge Base: recall@5 was 92.4% vs 87.2% on SQuAD and 87.0% vs 68.8% on COVID-QA.
- **The agent did not beat plain RAG** (BERTScore 77.3 and 46.8 against 86.0 and 56.1 with BM25). With BM25 it reached its 8-call limit on 7.2% (SQuAD) and 7.8% (COVID-QA) of questions and said "I don't know", in most of those cases after it had already retrieved the right passage.

Each result is one run. The intervals describe the sampling of test questions, not the run-to-run variation of the language model, which is not perfectly repeatable even at temperature 0.

## Screenshots

**Audience or end user: the class demo page.** Pick a test question (grouped by which system got it right) or type one; the page shows the BM25 passages, the reader's span and Nova Lite's answer side by side, with the reference answer and BERTScore for test questions.

![Class demo page, domain A](docs/images/screenshot-showcase-domain-a.png)

**Operator / audience: the AWS page.** The same question sent to plain RAG and to the agent on AWS; the agent's answer comes with a "grounded" badge, its tool calls, latency and cost. (Paper author names in the passage are covered with a bar.)

![AWS page, plain RAG vs agent](docs/images/screenshot-aws-agent.png)

## Skills demonstrated

| Area | What I did |
|---|---|
| **AI agents** | Strands agent with tools, a grounding check, a guardrail that replaces unsupported answers, a call limit and retries; deployed on Bedrock AgentCore Runtime; evaluated against plain RAG |
| **Data engineering** | ETL that turns two datasets into one format (documents, 200-word chunks with 50 words of overlap, gold-chunk links); split COVID-QA by paper so no paper is in both training and test; stratified sample of 500 SQuAD questions; AWS Glue job and S3 layout |
| **Machine learning** | Fine-tuned DistilBERT for span extraction with sliding windows; domain adaptation experiments; BERTScore, bootstrap confidence intervals and an error analysis designed around the metric's weaknesses |
| **Backend** | Lambda behind API Gateway; Bedrock Converse calls; Knowledge Base retrieval; EMF metrics; cost accounting per call |
| **Frontend** | Two small web pages in plain HTML and JavaScript: side-by-side answers, highlighted answer spans inside the passages, dark mode, safe rendering of text |
| **Security** | API key and rate limit on the API; private S3 with TLS only; least-privilege IAM with tests that fail on wildcard Bedrock permissions; no keys stored; demo servers listen only on the local machine |
| **Operations** | Everything defined in CDK and removed with one destroy command (a full teardown was run once and the stack was then rebuilt from scratch); CloudWatch dashboard, alarm and budget; per-run cost records |

## Tech stack

Python 3.13 · PyTorch · Hugging Face Transformers (DistilBERT) · rank-bm25 · bert-score · Amazon Bedrock (Nova Lite, Titan Text Embeddings V2, Knowledge Bases) · Amazon S3 Vectors · AWS Glue · AWS Lambda · API Gateway · Bedrock AgentCore Runtime · Strands Agents · AWS CDK (Python) · CloudWatch · pytest · ruff · Jupyter.

## Problems I solved

- **A runaway agent.** One unanswerable question made the agent search 86 times (87 tool calls, 3.6 million tokens, USD 0.22) although its prompt allowed one retry. I added a hard limit of 8 calls in code and a test with a scripted model that never stops searching.
- **Temporary Bedrock errors** stopped three long runs. The agent now retries the known temporary errors, abstains when an answer is too long, and still stops on errors that should stop a run (access, permissions).
- **Missing agent metrics.** The agent's cost and latency never reached CloudWatch because the container was not detected as a place that exports metrics. Found when checking the dashboard; fixed with one setting and a test.
- **A bug that only showed on a full run.** Windows read the saved predictions with the wrong text encoding and crashed scoring on a non-English character. Fixed and covered by a test.
- **A Glue job that could not install the project.** CDK stored the package under a hash name and pip rejects that. The wheel is now uploaded under its real name.
- **A region blocked by the organisation.** The account's policy denied the services in us-east-1, so the stack runs in us-east-2.
- **Stuck stack deletion.** A Knowledge Base data source stayed in "deleting" for an hour; deleting again finished it in minutes.
- **A metric that rewards wrong numbers.** Found while building the error analysis: a test caught that my first "wrong answer scored high" check missed the "20 mg for 10 mg" case.

## Cost

About **USD 2.4** of model calls was recorded for the whole study in the saved run files (failed attempts are not metered, so the true figure is slightly higher). A generative answer costs about USD 0.0001 and an agent answer about USD 0.0008. Training the three readers ran on a local GPU in about 6 minutes in total and cost nothing. The AWS infrastructure was deployed for short periods and deleted; I did not check the final AWS bill, so I do not claim an infrastructure cost.

## Documents in this repository

| Document | What it is |
|---|---|
| [deck/RAG-Under-Domain-Shift.pdf](deck/RAG-Under-Domain-Shift.pdf) | The 18-slide deck (PDF); the editable version with speaker notes is [deck/RAG-Under-Domain-Shift.pptx](deck/RAG-Under-Domain-Shift.pptx) |
| [docs/FORMULAS.md](docs/FORMULAS.md) | Every formula with a worked example |
| [docs/images/](docs/images/) | The architecture diagram (PNG and SVG) |

## Data

SQuAD v1.1 (Rajpurkar et al., 2016) and COVID-QA (Möller et al., 2020) are public datasets that belong to their authors; see their pages for their license terms. No data is stored here.

## License

Copyright (c) 2026 Jyothsna Anne. All rights reserved. This repository is for viewing only; see [LICENSE](LICENSE).
