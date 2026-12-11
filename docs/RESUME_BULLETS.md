# Resume bullets

Author: Jyothsna Anne · Project: RAG Under Domain Shift

Every number below was measured in this project. The right-hand column of the second table says where each one comes from.

## Project line

**RAG Under Domain Shift** (CMSC 516, Fall 2026): measured how two question-answering systems lose accuracy when the documents change from Wikipedia to COVID-19 papers. Python, PyTorch, Amazon Bedrock, AWS CDK, Strands Agents.

## Seven bullets

- Built and compared two question-answering systems, a fine-tuned DistilBERT span reader and a retrieval-augmented generator on Amazon Nova Lite, in two domains (Wikipedia and COVID-19 papers), scoring 500 and 539 test questions with BERTScore and 95% bootstrap confidence intervals.
- Measured a 39.3-point BERTScore drop (75.2 to 35.9) for the reader and a 29.9-point drop (86.0 to 56.1) for the generator when moving to COVID-19 papers, and showed the 9.3-point gap between the drops is significant (95% interval 3.0 to 15.8).
- Sorted all 1,039 test questions into four groups (both right, only one right, both wrong) and attributed the errors: of 262 wrong generator answers on COVID-19 questions, retrieval missed the passage for 69 and the model misread a retrieved passage for 193. Found wrong-number answers that BERTScore scored as high as 92.
- Defined the AWS platform as code with CDK (about 25 resources: S3, Glue ETL, Bedrock Knowledge Base on S3 Vectors, Lambda, API Gateway with an API key and throttling, CloudWatch, budget), with least-privilege IAM rules enforced by tests; the stack deploys in about 2 minutes.
- Deployed a Strands agent with search, read and grounding-check tools on Bedrock AgentCore Runtime; after one question used 87 tool calls (USD 0.22), added an 8-call limit and retries for temporary Bedrock errors.
- Compared BM25 with a Bedrock Knowledge Base on identical chunks: BM25 placed the right chunk in the top 5 for 87.0% of COVID-19 questions against 68.8%, and gave generative answers that scored 11.3 BERTScore points higher (95% interval 8.1 to 14.4).
- Wrote 67 offline tests, including a real agent loop driven by a scripted model, and tracked cost per run: about USD 2.4 of model calls for the whole study.

## Three-bullet version

- Built and compared a fine-tuned DistilBERT reader and an Amazon Nova Lite RAG system across a Wikipedia to COVID-19 domain shift (BERTScore, 500 and 539 test questions, 95% bootstrap intervals); the reader lost 39.3 points and the generator 29.9 (the 9.3-point gap has a 95% interval of 3.0 to 15.8).
- Deployed the system on AWS with CDK (Bedrock Knowledge Base, Glue, Lambda, API Gateway, Strands agent on AgentCore Runtime, CloudWatch) and fixed failures found in testing, such as an agent that made 87 tool calls on one question (now capped at 8).
- Sorted every test question into four groups and traced errors to retrieval or to misreading (69 versus 193 of 262 wrong COVID-19 answers); wrote 67 offline tests.

## Where each number comes from

| Number | Source |
|---|---|
| 75.2 to 35.9, 86.0 to 56.1, drops 39.3 and 29.9, gap 9.3 [3.0, 15.8] | `results/analysis.md`, `results/findings.md` section 5, notebook section 5 |
| 500 and 539 questions; 1,039 total | `results/findings.md` section 5 |
| 262 wrong, 69 retrieval missed, 193 misread | notebook section 6.3 (BM25, cutoff 60) |
| BERTScore up to 92 for a wrong number | notebook section 6.4 (19.3% answered as 15.2%) |
| About 25 resources, 2 minutes | the synthesized CDK template; the second stack deployment took 110 seconds |
| 87 tool calls, USD 0.22 | the first agent trial (`aidlc-docs/audit.md`) |
| 87.0% vs 68.8%, 11.3 [8.1, 14.4] | `results/retrieval_bm25.json`, `results/retrieval_bedrock_kb.json`, `results/analysis.md` |
| 67 tests | `pytest -q` |
| About USD 2.4 | the sum of the recorded costs in the saved run files; failed attempts are not metered |

## Do not claim

- That the agent beat plain RAG. It scored lower (BERTScore 77.3 and 46.8 against 86.0 and 56.1 with BM25), partly because of the 8-call limit.
- That the Knowledge Base improved retrieval. BM25 was better here.
- An AWS infrastructure cost or a final AWS bill; neither was measured.
- That continuous integration passes; the workflow is written but has not run on GitHub.
- Precision beyond one run on one sample: the intervals cover the sampling of test questions, not the run-to-run variation of the language model.
