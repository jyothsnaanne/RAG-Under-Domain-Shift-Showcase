# Deployment guide: from a fresh clone to results

Author: Jyothsna Anne · Project: RAG Under Domain Shift

Steps 1 to 3 need no AWS account. Steps 4 to 8 create AWS resources and cost a little money (see [Cost](#cost)). Commands are **PowerShell on Windows**, which is what I used. `make` is not available on Windows; the `Makefile` has the same commands for macOS and Linux. Times are what I measured.

## 0. Prerequisites

- Python 3.11 or newer (tested on 3.13) and Node.js 20 or newer (for the AWS CDK).
- An NVIDIA GPU is optional. The readers trained in about 6 minutes in total on a workstation GPU; on a CPU it is much slower, and `notebooks/train_reader_colab.ipynb` runs the same training on Google Colab.
- For AWS: an account with credentials configured (`aws configure` or SSO) and **Bedrock model access** to **Amazon Titan Text Embeddings V2** and **Amazon Nova Lite** in your Region. Turning a model on is free; you pay per use.
- Your organisation may restrict Regions. Mine blocked CloudFormation, Knowledge Bases and Glue in us-east-1, so I used **us-east-2**.

## 1. Install and test (offline, a few minutes)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU build; pick the CUDA version for your card, or skip for CPU
.venv\Scripts\python.exe -m pip install -e ".[retrieval,reader,eval,agent,aws,notebook,dev]"
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m pytest -q          # 67 tests: data, retrieval, reader, RAG, agent loop, API, infrastructure rules, notebook
.venv\Scripts\python.exe -m ruff check .       # lint
```

## 2. Data and the retrieval baseline (no AWS, about 10 seconds plus the download)

```powershell
.venv\Scripts\python.exe -m rds.data.etl                                   # downloads SQuAD v1.1 and COVID-QA (about 80 MB) into data/
.venv\Scripts\python.exe scripts/run_retrieval_eval.py --retriever bm25     # recall@1, 5, 10 for both domains
.venv\Scripts\python.exe scripts/run_experiments.py --systems lexical       # a baseline that needs no training
```

## 3. Train the readers (local GPU)

```powershell
.venv\Scripts\python.exe -m rds.reader.train_reader --train-domain squad                       # 296 s
.venv\Scripts\python.exe -m rds.reader.train_reader --train-domain covidqa --epochs 4          # 42 s
.venv\Scripts\python.exe -m rds.reader.train_reader --train-domain covidqa --epochs 4 --init-from models/reader-squad --output-dir models/reader-squad_covidqa   # 39 s
```

Note: the SQuAD reader uses 2 epochs and the COVID-QA readers 4, because COVID-QA has only 1,480 training questions. This is a difference between the two domains' training that the study reports.

## 4. Configure and deploy the AWS stack (about 2 minutes)

The stack creates about 25 resources: an S3 bucket, a Glue job, a Bedrock Knowledge Base on S3 Vectors, a Lambda function, an API Gateway with an API key, a CloudWatch dashboard and alarm, a budget and the IAM roles.

1. Copy `infra/deploy.local.example.json` to `infra/deploy.local.json` (it is git-ignored) and fill in the blanks: `region`, `budgetEmail`, `budgetUsd`. Leave `agentRuntimeArn` blank for now.
2. Build the package for the Glue job and the demo examples:

```powershell
.venv\Scripts\python.exe -m pip wheel . -w dist --no-deps
.venv\Scripts\python.exe scripts/make_demo_examples.py      # the 3 few-shot examples the API uses (infra/few_shot.json)
```

3. Deploy. On Windows `infra/cdk.json` calls `python3`, so pass the app command:

```powershell
cd infra
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
npx -y aws-cdk@2 bootstrap --app "`"$py`" app.py"        # once per account and Region (it may already exist)
npx -y aws-cdk@2 deploy --require-approval never --outputs-file ..\logs\stack-outputs.json --app "`"$py`" app.py"
cd ..
```

On macOS or Linux: `cd infra && npx -y aws-cdk@2 deploy`. AWS emails a confirmation to the budget address; confirm it. The outputs file holds the Knowledge Base ID, bucket, API URL and key ID that later scripts read.

## 5. Load the documents into the Knowledge Base (about 15 minutes)

```powershell
$env:AWS_DEFAULT_REGION = "us-east-2"
.venv\Scripts\python.exe scripts/ingest.py --region us-east-2     # upload, Glue ETL (about 3 minutes), then Knowledge Base indexing
```

Only the **test** chunks are indexed (2,229 SQuAD and 778 COVID-QA). Indexing can report a few failed chunks with "the server encountered an internal error". That is temporary: run the indexing job again, then count the vectors (3,007 expected).

Check retrieval against BM25 (recall@5 was 87.2% on SQuAD and 68.8% on COVID-QA with the Knowledge Base):

```powershell
.venv\Scripts\python.exe scripts/run_retrieval_eval.py --retriever bedrock_kb --kb-id <KnowledgeBaseId> --out results/retrieval_bedrock_kb.json
```

## 6. Deploy the agent to AgentCore Runtime (about 5 minutes)

The AgentCore command-line tool goes in its own environment so it cannot change the versions in `.venv`. It built the container in AWS (no Docker needed).

```powershell
python -m venv .venv-agentcore
.venv-agentcore\Scripts\python.exe -m pip install bedrock-agentcore-starter-toolkit==0.3.14
$env:AGENTCORE_SUPPRESS_RECOMMENDATION = "1"
cd src
..\.venv-agentcore\Scripts\agentcore.exe configure -e rds/agent/agentcore_app.py -rf requirements-agent.txt -er <AgentCoreRoleArn> -n rds_qa_agent -r us-east-2 -dt container -dm -ni
..\.venv-agentcore\Scripts\agentcore.exe deploy -a rds_qa_agent --env KNOWLEDGE_BASE_ID=<KnowledgeBaseId> --env RDS_EMF_STDOUT=1
cd ..
```

- `RDS_EMF_STDOUT=1` is required. Without it the agent's metrics are not exported to CloudWatch.
- `-dm` skips the AgentCore Memory resource, which the agent does not use. The tool's `launch` command is now called `deploy`.

Put the printed **Agent ARN** into `infra/deploy.local.json` as `agentRuntimeArn` and run the `cdk deploy` command from step 4 again; this lets the API call the agent.

## 7. Try it

```powershell
.venv\Scripts\python.exe scripts/showcase_demo.py     # http://127.0.0.1:8770: non-generative vs generative, side by side (local; needs Bedrock, or add --offline; --readers-only needs no AWS and no generative prediction files, and shows only the BM25 passages and the non-generative answer)
.venv\Scripts\python.exe scripts/demo_ui.py            # http://127.0.0.1:8765: plain RAG vs the agent through the deployed API
.venv\Scripts\python.exe scripts/try_agent.py "How many nucleotides does bovine coronavirus contain?" --collection medical    # the agent's steps in the terminal
.venv\Scripts\python.exe scripts/demo_check.py         # compares live API answers with the saved evaluation
```

The agent's first call after a deployment takes about 13 seconds; later calls take about 4 seconds. The CloudWatch dashboard `rag-domain-shift` shows latency, tokens and cost for each system.

## 8. Run the study and build the notebook

```powershell
$r = "us-east-2"
.venv\Scripts\python.exe scripts/run_experiments.py --systems lexical,extractive,rag --retriever bm25 --region $r --out-dir results/bm25 --bertscore
.venv\Scripts\python.exe scripts/run_experiments.py --systems lexical,extractive,rag --retriever bedrock_kb --kb-id <KnowledgeBaseId> --region $r --out-dir results/kb --bertscore
.venv\Scripts\python.exe scripts/run_experiments.py --systems agent --experiments exp1 --retriever bm25 --region $r --out-dir results/bm25
.venv\Scripts\python.exe scripts/cache_bertscores.py          # per-question BERTScores the notebook reads
.venv\Scripts\python.exe scripts/analyze_results.py           # confidence intervals and error kinds
.venv\Scripts\python.exe scripts/build_notebook.py            # builds and runs notebooks/final_project.ipynb
```

Run a cheap trial first (`--limit 20`). Predictions are saved after every question, so an interrupted run resumes.

## Cost

Measured in the run files (USD, Amazon Nova Lite, Bedrock):

| Run | Cost |
|---|---|
| Generative RAG, both domains, one retriever (4 runs) | about 0.25 |
| Agent, both domains, one retriever | 0.79 (BM25) and 0.89 (Knowledge Base) |
| Whole study, as recorded | about 2.4 |
| One generative answer | about 0.0001 |
| One agent answer | about 0.0008 |

Failed attempts are not metered, so the true model cost is slightly higher. Prices come from a table in `src/rds/generative/bedrock_rag.py` that was not re-checked against the AWS price list. I did not measure the cost of the AWS infrastructure; idle, it has no per-hour compute (S3 Vectors, Lambda and API Gateway charge by use, and the AgentCore container image costs a little to store). The stack's budget is filtered by a resource tag, which model calls do not carry, so it cannot see model spending. Use the per-run costs above instead.

## 9. Tear down (always)

Remove the agent first, then the stack, because the stack owns the agent's role:

```powershell
cd src
..\.venv-agentcore\Scripts\agentcore.exe destroy -a rds_qa_agent         # use --dry-run first to see what it will delete
cd ..\infra
npx -y aws-cdk@2 destroy --force --app "`"$py`" app.py"                   # $py as in step 4
```

- If the stack ends in `DELETE_FAILED` on `KbDataSource` (the data source stays in "deleting"), delete the stack again; it finished in about 4 minutes the second time.
- Afterwards list what is left (read-only) and remove only items that belong to this project: the container repository `bedrock-agentcore-rds_qa_agent`, the build project `bedrock-agentcore-rds_qa_agent-builder`, its build role, the log groups under `/aws/bedrock-agentcore/runtimes/rds_qa_agent-*` and the file `rds_qa_agent/source.zip` in the shared build-source bucket. Never delete a bucket or repository that other projects in the account use.

## Problems I met and how they were solved

| Symptom | Cause | Fix |
|---|---|---|
| CloudFormation or Glue "denied by a service control policy" | The organisation blocks some Regions | Use another Region (I used us-east-2) |
| `make` not found | Windows | Use the PowerShell commands above |
| `python3 app.py` not found when running CDK | `infra/cdk.json` uses `python3` | Pass `--app "<python> app.py"` as in step 4 |
| Glue job fails: "not a valid wheel filename" | CDK names uploaded files by hash | Fixed in the code: `ingest.py` uploads the wheel under its real name |
| Scoring crashes on a non-English character | Windows reads text files with the wrong encoding | Fixed: every file read and write names UTF-8 |
| Agent loops on a question the search cannot answer | The prompt alone does not stop it | Fixed: hard limit of 8 tool calls |
| Agent runs stop on "ModelErrorException" or "invalid sequence as part of ToolUse" | Temporary Bedrock errors | Fixed: up to 3 attempts for these errors only |
| No agent metrics in CloudWatch | The container is not detected as exporting metrics | Deploy with `--env RDS_EMF_STDOUT=1` |
| Indexing reports a few failed chunks | Temporary server error | Run the indexing again |
