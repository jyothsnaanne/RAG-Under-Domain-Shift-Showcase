PY ?= python
export PYTHONPATH := src

.PHONY: install data retrieval baseline test lint wheel synth deploy ingest train-squad train-covidqa train-squad-covidqa experiments agent-local destroy

install:            ## local dev environment
	$(PY) -m pip install -e ".[retrieval,agent,aws,dev]"

data:               ## U1: download + ETL into data/processed
	$(PY) -m rds.data.etl

retrieval:          ## U2: BM25 recall@k on both domains (no AWS, ~5 s)
	$(PY) scripts/run_retrieval_eval.py --retriever bm25

baseline:           ## U6: offline lexical baseline through the full evaluation harness
	$(PY) scripts/run_experiments.py --systems lexical

test:               ## all unit, agent and infrastructure tests (offline)
	$(PY) -m pytest -q

lint:
	ruff check src scripts tests infra

wheel:              ## package used by the Glue job
	$(PY) -m pip wheel -q . -w dist --no-deps

synth: wheel
	cd infra && npx -y aws-cdk@2 synth -q

deploy: wheel       ## U7: deploy the stack (make deploy EMAIL=you@example.com)
	cd infra && npx -y aws-cdk@2 deploy -c budgetEmail=$(EMAIL) --require-approval broadening

ingest:             ## upload raw data, run Glue ETL, index the Knowledge Base
	$(PY) scripts/ingest.py

train-squad:        ## U3: Experiment 1 / 2a reader (GPU recommended; or use scripts/launch_sagemaker_training.py)
	$(PY) -m rds.reader.train_reader --train-domain squad

train-covidqa:      ## U3: Experiment 2b reader (same architecture, different data)
	$(PY) -m rds.reader.train_reader --train-domain covidqa --epochs 4

train-squad-covidqa: ## U3: Experiment 2c (bonus): SQuAD reader further trained on COVID-QA
	$(PY) -m rds.reader.train_reader --train-domain covidqa --epochs 4 --init-from models/reader-squad --output-dir models/reader-squad_covidqa

experiments:        ## U6: everything (make experiments KB=XXXXXXXXXX)
	$(PY) scripts/run_experiments.py --systems lexical,extractive,rag,agent --bertscore
	$(PY) scripts/run_experiments.py --systems lexical,extractive,rag,agent --retriever bedrock_kb --kb-id $(KB) --bertscore --out-dir results/bedrock_kb

agent-local:        ## U5: run the AgentCore app on http://localhost:8080 (needs KNOWLEDGE_BASE_ID)
	$(PY) -m rds.agent.agentcore_app

destroy:            ## remove every billable resource
	cd infra && npx -y aws-cdk@2 destroy
