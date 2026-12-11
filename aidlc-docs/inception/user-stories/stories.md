# User stories

**Stage:** 2.4 User Stories · **Personas:** *Researcher* (runs the experiments), *Clinician-analyst* (asks questions of the medical papers), *Platform engineer* (deploys and pays for the stack)

| ID | Story | Acceptance criteria (Given / When / Then) |
|---|---|---|
| US-1 | As a researcher, I want both datasets in one schema so that every system reads the same input. | Given the raw JSON, when `make data` runs, then `data/processed/{squad,covidqa}/` holds the documents, chunks and questions, with split counts matching the proposal. |
| US-2 | As a researcher, I want to know whether a wrong answer came from retrieval or from the reader. | Given a prediction, when it is scored, then it carries `retrieval_hit` (true/false) for recall@k. |
| US-3 | As a clinician-analyst, I want a short answer with the passage it came from. | Given a question, when I call `/ask`, then the response has `answer`, `sources[]` (doc ID and text) and `system`. |
| US-4 | As a clinician-analyst, I want the system to say "I don't know" rather than invent an answer. | Given no supporting evidence, when the agent's grounding check fails twice, then it returns "I don't know". |
| US-5 | As a researcher, I want to train the same reader on two datasets with one flag. | Given `--train-domain squad` or `--train-domain covidqa`, when training runs, then the model is saved with the domain in its name and nothing else changes. |
| US-6 | As a platform engineer, I want one command to deploy and one to tear down. | Given AWS credentials, when `cdk deploy` and then `cdk destroy` run, then no billable resource remains. |
| US-7 | As a platform engineer, I want to see cost per question. | Given traffic, when I open the CloudWatch dashboard, then I see p50/p95 latency, tokens and estimated USD per system. |
