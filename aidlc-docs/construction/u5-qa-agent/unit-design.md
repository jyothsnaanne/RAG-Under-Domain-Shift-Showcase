# U5 QA agent (agentic AI)

**Stages:** 3.1 Functional Design · 3.2–3.3 NFR · 3.5 Code Generation · **Traces to:** FR-7 · US-3, US-4

## Functional design
- **Framework:** Strands Agents with `BedrockModel`. Tools: `list_collections`, `search_documents`, `extract_answer_span` (calls the U3 reader), `check_grounding`.
- **Loop:** route → retrieve → draft → verify → (one reformulated retry) → structured `FinalAnswer` (Pydantic).
- **Loop limits in code (added in B6):** the agent is cancelled after **8 tool calls** (`max_tool_calls`) and then answers "I don't know". The prompt alone did not stop it: in the B6 trial one question that retrieval missed caused 87 tool calls, 3.6M input tokens and USD 0.22. Each result records `tool_limit_hit`.
- **Error handling in code (added in B6):** up to 3 attempts on temporary Bedrock errors (`modelStreamErrorException`, `ModelErrorException`, `InternalServerException`, `ServiceUnavailableException`); a `MaxTokensReachedException` is not retried. After the last failed attempt the answer is "I don't know" and the error is stored in the result (`error`). Access, permission, throttling and other errors are not caught, so they stop a run.
- **Guardrail in code:** if the cited chunk does not support the answer (fewer than 80% of its content words appear in the chunk), the answer is replaced with "I don't know". The prompt is not trusted to enforce this.

## Non-functional design
Hosted on Bedrock AgentCore Runtime (`BedrockAgentCoreApp`), with a least-privilege execution role from CDK. Emits tool-call and retry counts as metrics. A full trace is returned for evaluation.

## Code
`src/rds/agent/{tools,qa_agent,agentcore_app}.py`

## Tests
`tests/test_agent.py`: runs the **real Strands event loop** with a scripted model. It covers the full search → check → answer path, the guardrail blocking an ungrounded answer, the tool-call cap stopping a runaway search loop (a scripted model that searches 40 times), retries of temporary errors, abstention after repeated errors, no retry on max_tokens, and unrelated errors still being raised.
