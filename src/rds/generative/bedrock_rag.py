"""U4 Generative RAG: retrieve -> few-shot grounded prompt -> Bedrock Converse API."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from rds.generative.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_messages, parse_answer
from rds.observability import emit_metrics

DEFAULT_MODEL_ID = "us.amazon.nova-lite-v1:0"  # check the Bedrock console for IDs enabled in your account/Region

# USD per 1,000 tokens (input, output). Update from the Bedrock pricing page before reporting cost.
PRICE_PER_1K = {
    "us.amazon.nova-lite-v1:0": (0.00006, 0.00024),
    "us.amazon.nova-micro-v1:0": (0.000035, 0.00014),
}


@dataclass
class RagAnswer:
    answer: str
    source_chunk_id: str | None
    passages: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    raw: str = ""


class BedrockRAG:
    name = "bedrock_rag"

    def __init__(self, retriever, examples: list[dict], model_id: str = DEFAULT_MODEL_ID,
                 k: int = 5, client: Any | None = None, region: str | None = None, max_tokens: int = 200):
        if client is None:
            import boto3
            client = boto3.client("bedrock-runtime", region_name=region)
        self.client, self.retriever, self.examples = client, retriever, examples
        self.model_id, self.k, self.max_tokens = model_id, k, max_tokens

    def generate(self, question: str, passages) -> RagAnswer:
        t0 = time.perf_counter()
        resp = self.client.converse(
            modelId=self.model_id,
            system=[{"text": SYSTEM_PROMPT}],
            messages=build_messages(question, passages, self.examples),
            inferenceConfig={"maxTokens": self.max_tokens, "temperature": 0.0},
        )
        latency = (time.perf_counter() - t0) * 1000
        text = resp["output"]["message"]["content"][0]["text"]
        usage = resp.get("usage", {})
        tin, tout = usage.get("inputTokens", 0), usage.get("outputTokens", 0)
        pin, pout = PRICE_PER_1K.get(self.model_id, (0.0, 0.0))
        answer, src = parse_answer(text)
        src_id = passages[src - 1].chunk_id if src and 0 < src <= len(passages) else None
        out = RagAnswer(answer, src_id, passages, tin, tout, latency, tin / 1000 * pin + tout / 1000 * pout, text)
        emit_metrics("RagDomainShift", {"System": self.name, "Model": self.model_id},
                     {"LatencyMs": latency, "InputTokens": tin, "OutputTokens": tout, "CostUSD": out.cost_usd},
                     {"prompt_version": PROMPT_VERSION})
        return out

    def answer(self, question: str) -> RagAnswer:
        return self.generate(question, self.retriever.search(question, k=self.k))
