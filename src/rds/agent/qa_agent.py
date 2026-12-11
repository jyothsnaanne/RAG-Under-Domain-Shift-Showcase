"""U5 Agentic RAG: a Strands agent that plans, routes, retrieves, answers and self-checks.

Loop (enforced by the system prompt and checked in code):
  1. pick a collection (or use the one given)      -> list_collections
  2. retrieve passages                             -> search_documents
  3. draft the answer (optionally with the reader) -> extract_answer_span
  4. verify the answer is supported                -> check_grounding
  5. if the check fails: reformulate and search once more, else answer "I don't know"
"""
from __future__ import annotations

import time

from pydantic import BaseModel, Field

from rds.agent.tools import QAToolbox, build_strands_tools, grounding_score
from rds.generative.bedrock_rag import DEFAULT_MODEL_ID, PRICE_PER_1K
from rds.observability import emit_metrics

AGENT_SYSTEM_PROMPT = """You are a careful research assistant that answers questions from document collections.

Procedure:
1. If no collection is named, call list_collections and choose the most relevant one.
2. Call search_documents with a focused query.
3. Write the SHORTEST phrase, copied from a passage, that fully answers the question.
   You may call extract_answer_span to get a candidate span from the fine-tuned reader.
4. Call check_grounding with your answer and its chunk_id.
5. If the check FAILS, rewrite the query (synonyms, key entities) and search ONE more time, then check again.
6. If you still cannot find support, the answer is "I don't know".
Never answer from memory. Never cite a chunk_id you did not retrieve."""


# Server-side errors that a retry can fix. Access, validation and throttling errors are deliberately not here.
TRANSIENT_ERROR_CODES = {"modelStreamErrorException", "ModelErrorException", "InternalServerException",
                         "ServiceUnavailableException"}


class FinalAnswer(BaseModel):
    answer: str = Field(description="Short answer copied from a passage, or \"I don't know\".")
    chunk_id: str | None = Field(default=None, description="chunk_id of the supporting passage")
    collection: str | None = Field(default=None, description="collection the answer came from")


class QAAgent:
    name = "agentic_rag"

    def __init__(self, toolbox: QAToolbox, model_id: str = DEFAULT_MODEL_ID, region: str | None = None,
                 model=None, max_tokens: int = 400, max_tool_calls: int = 8):
        from strands import Agent
        from strands.models import BedrockModel

        # Hard cap: a normal question needs 2-4 tool calls. Without it, one unanswerable question looped
        # for 87 calls (3.6M tokens, USD 0.22) in the B6 trial, because the prompt alone did not stop it.
        self.max_tool_calls = max_tool_calls
        self.toolbox, self.model_id = toolbox, model_id
        self.model = model or BedrockModel(model_id=model_id, region_name=region,
                                           temperature=0.0, max_tokens=max_tokens)
        self._Agent = Agent

    def _run_once(self, prompt: str):
        """One agent attempt. Returns (result, number of tool calls requested)."""
        from strands.hooks import BeforeToolCallEvent

        self.toolbox.trace.clear()
        self.toolbox.seen.clear()
        agent = self._Agent(model=self.model, tools=build_strands_tools(self.toolbox),
                            system_prompt=AGENT_SYSTEM_PROMPT, callback_handler=None)
        calls = 0

        def limit_tool_calls(event: BeforeToolCallEvent) -> None:
            nonlocal calls
            calls += 1
            if calls > self.max_tool_calls:
                event.cancel_tool = f"Tool call limit ({self.max_tool_calls}) reached. Stop; answer \"I don't know\"."
                agent.cancel(after_current_tools=True)

        agent.hooks.add_callback(BeforeToolCallEvent, limit_tool_calls)
        try:
            return agent(prompt, structured_output_model=FinalAnswer), calls
        finally:
            self._last_calls = calls

    def answer(self, question: str, collection: str | None = None) -> dict:
        from botocore.exceptions import ClientError
        from strands.types.exceptions import EventLoopException, MaxTokensReachedException

        prompt = question if collection is None else f"Collection: {collection}\nQuestion: {question}"
        t0 = time.perf_counter()
        result, calls, error = None, 0, None
        for _ in range(3):  # transient Bedrock/model errors seen in B6 (invalid tool use, "try again"): retry
            try:
                result, calls = self._run_once(prompt)
                error = None
                break
            except MaxTokensReachedException as e:
                # The answer did not fit in max_tokens. A retry at temperature 0 gives the same result, so abstain.
                error, calls = f"max_tokens: {str(e)[:120]}", self._last_calls
                break
            except (EventLoopException, ClientError) as e:
                original = getattr(e, "original_exception", e)  # EventLoopException wraps the Bedrock error
                if not (isinstance(original, ClientError)
                        and original.response["Error"]["Code"] in TRANSIENT_ERROR_CODES):
                    raise  # credentials, permissions, throttling, bugs: stop the run instead of hiding them
                error, calls = str(original)[:200], self._last_calls
        latency = (time.perf_counter() - t0) * 1000
        limit_hit = calls > self.max_tool_calls
        if result is None:  # both attempts failed: abstain, and keep the error visible in the results
            final, tin, tout = FinalAnswer(answer="I don't know"), 0, 0
        else:
            final = result.structured_output or FinalAnswer(answer=str(result).strip() or "I don't know")
            usage = result.metrics.get_summary().get("accumulated_usage", {})
            tin, tout = usage.get("inputTokens", 0), usage.get("outputTokens", 0)

        # Code-level guardrail: never return an answer that fails the grounding check.
        passage = self.toolbox.seen.get(final.chunk_id or "")
        grounded = passage is not None and grounding_score(final.answer, passage.text) >= 0.8
        answer = final.answer if grounded or final.answer.lower().startswith("i don't know") else "I don't know"

        pin, pout = PRICE_PER_1K.get(self.model_id, (0.0, 0.0))
        searches = sum(t["tool"] == "search" for t in self.toolbox.trace)
        out = {
            "answer": answer, "chunk_id": final.chunk_id, "collection": final.collection,
            "grounded": grounded, "guardrail_overrode": answer != final.answer, "tool_limit_hit": limit_hit,
            "error": error, "tool_calls": len(self.toolbox.trace), "searches": searches,
            "input_tokens": tin, "output_tokens": tout, "latency_ms": latency,
            "cost_usd": tin / 1000 * pin + tout / 1000 * pout, "trace": list(self.toolbox.trace),
        }
        emit_metrics("RagDomainShift", {"System": self.name, "Model": self.model_id},
                     {"LatencyMs": latency, "InputTokens": tin, "OutputTokens": tout,
                      "CostUSD": out["cost_usd"], "ToolCalls": out["tool_calls"], "Retries": max(0, searches - 1)})
        return out
