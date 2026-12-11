"""Deploy the QA agent to Amazon Bedrock AgentCore Runtime.

Local test:   python -m rds.agent.agentcore_app      then POST to http://localhost:8080/invocations
Deploy:       see docs/DEPLOYMENT.md (AgentCore starter toolkit: `agentcore configure` / `agentcore launch`)

Environment:  KNOWLEDGE_BASE_ID (required), MODEL_ID, AWS_REGION
"""
from __future__ import annotations

import os

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from rds.agent.qa_agent import QAAgent
from rds.agent.tools import QAToolbox
from rds.retrieval.bedrock_kb import BedrockKBRetriever

app = BedrockAgentCoreApp()
_agent: QAAgent | None = None


def get_agent() -> QAAgent:
    global _agent
    if _agent is None:
        kb = os.environ["KNOWLEDGE_BASE_ID"]
        region = os.environ.get("AWS_REGION")
        toolbox = QAToolbox(retrievers={
            "wikipedia": BedrockKBRetriever(kb, "squad", region=region),
            "medical": BedrockKBRetriever(kb, "covidqa", region=region),
        })
        _agent = QAAgent(toolbox, model_id=os.environ.get("MODEL_ID", "us.amazon.nova-lite-v1:0"), region=region)
    return _agent


@app.entrypoint
def invoke(payload: dict) -> dict:
    question = (payload or {}).get("question", "").strip()
    if not question:
        return {"error": "payload must contain a non-empty 'question'"}
    result = get_agent().answer(question, payload.get("collection"))
    if not payload.get("include_trace"):
        result.pop("trace", None)
    return result


if __name__ == "__main__":
    app.run()
