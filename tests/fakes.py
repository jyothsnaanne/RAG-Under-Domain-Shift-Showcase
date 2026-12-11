"""Test doubles: fake AWS clients and a scripted Strands model, so tests need no AWS account."""
from __future__ import annotations

import io
import json
import uuid

from strands.models.model import Model


class FakeBedrockRuntime:
    def __init__(self, reply: str, input_tokens: int = 900, output_tokens: int = 12):
        self.reply, self.calls = reply, []
        self.usage = {"inputTokens": input_tokens, "outputTokens": output_tokens}

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {"output": {"message": {"role": "assistant", "content": [{"text": self.reply}]}},
                "usage": self.usage, "metrics": {"latencyMs": 5}}


class FakeAgentRuntime:
    """Fake bedrock-agent-runtime client for the Knowledge Base retrieve() call."""

    def __init__(self, results: list[dict]):
        self.results, self.calls = results, []

    def retrieve(self, **kwargs):
        self.calls.append(kwargs)
        return {"retrievalResults": self.results}


class FakeSageMakerRuntime:
    def __init__(self, answers: dict):
        self.answers = answers

    def invoke_endpoint(self, **kwargs):
        body = json.loads(kwargs["Body"])
        ans, score = self.answers.get(body["inputs"]["context"], ("", 0.0))
        return {"Body": io.BytesIO(json.dumps({"answer": ans, "score": score}).encode())}


class ScriptedModel(Model):
    """Replays a fixed list of assistant turns. Each turn is either
    {"tool": name, "input": {...}} or {"text": "..."}."""

    def __init__(self, turns: list[dict]):
        self.turns, self.i, self.config = turns, 0, {}

    def update_config(self, **cfg):
        self.config.update(cfg)

    def get_config(self):
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        turn = self.turns[min(self.i, len(self.turns) - 1)]
        self.i += 1
        yield {"messageStart": {"role": "assistant"}}
        if "tool" in turn:
            yield {"contentBlockStart": {"start": {"toolUse": {"name": turn["tool"], "toolUseId": uuid.uuid4().hex[:12]}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(turn["input"])}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockDelta": {"delta": {"text": turn["text"]}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 500, "outputTokens": 20, "totalTokens": 520},
                            "metrics": {"latencyMs": 1}}}
