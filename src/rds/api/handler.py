"""U7 API: POST /ask -> {answer, sources, system}. Runs in AWS Lambda behind API Gateway.

system = "rag"   -> Knowledge Base retrieval + Bedrock Converse in this Lambda
system = "agent" -> forwards to the agent on Bedrock AgentCore Runtime (AGENT_RUNTIME_ARN)
"""
from __future__ import annotations

import json
import os
import uuid

DOMAINS = {"wikipedia": "squad", "medical": "covidqa", "squad": "squad", "covidqa": "covidqa"}
_rag_cache: dict = {}


def _response(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def _rag(domain: str):
    if domain not in _rag_cache:
        from rds.generative.bedrock_rag import BedrockRAG
        from rds.retrieval.bedrock_kb import BedrockKBRetriever
        examples = json.loads(os.environ.get("FEW_SHOT_EXAMPLES", "[]"))
        _rag_cache[domain] = BedrockRAG(BedrockKBRetriever(os.environ["KNOWLEDGE_BASE_ID"], domain), examples,
                                        model_id=os.environ.get("MODEL_ID", "us.amazon.nova-lite-v1:0"))
    return _rag_cache[domain]


def _agent(question: str, collection: str | None, include_trace: bool = False) -> dict:
    import boto3
    client = boto3.client("bedrock-agentcore")
    resp = client.invoke_agent_runtime(
        agentRuntimeArn=os.environ["AGENT_RUNTIME_ARN"], runtimeSessionId=str(uuid.uuid4()) + "-rds",
        payload=json.dumps({"question": question, "collection": collection, "include_trace": include_trace}).encode())
    return json.loads(resp["response"].read())


def handler(event, context):
    try:
        body = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return _response(400, {"error": "body must be JSON"})
    question = str(body.get("question", "")).strip()
    system = body.get("system", "rag")
    collection = body.get("collection", "medical")
    if not question or len(question) > 500:
        return _response(400, {"error": "question must be 1-500 characters"})
    if collection not in DOMAINS or system not in ("rag", "agent"):
        return _response(400, {"error": "collection must be wikipedia|medical, system must be rag|agent"})
    if system == "agent":
        if not os.environ.get("AGENT_RUNTIME_ARN"):
            return _response(501, {"error": "agent runtime not deployed yet"})
        try:
            return _response(200, {"system": "agent", **_agent(question, collection, bool(body.get("include_trace")))})
        except Exception as e:  # noqa: BLE001 - API boundary: readable error instead of a bare 502; details stay in the log
            print(f"agent call failed: {type(e).__name__}: {e}")
            return _response(502, {"error": f"agent call failed ({type(e).__name__})"})
    try:
        r = _rag(DOMAINS[collection]).answer(question)
    except Exception as e:  # noqa: BLE001 - API boundary, same reason as above
        print(f"rag call failed: {type(e).__name__}: {e}")
        return _response(502, {"error": f"rag call failed ({type(e).__name__})"})
    return _response(200, {
        "system": "rag", "answer": r.answer, "source_chunk_id": r.source_chunk_id,
        "sources": [{"chunk_id": p.chunk_id, "text": p.text[:500]} for p in r.passages],
        "usage": {"input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "cost_usd": r.cost_usd},
    })
