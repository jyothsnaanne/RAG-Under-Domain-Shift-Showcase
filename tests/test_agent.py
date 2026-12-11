import pytest
from fakes import ScriptedModel

from rds.agent.qa_agent import QAAgent
from rds.agent.tools import QAToolbox, grounding_score
from rds.retrieval.bm25 import BM25Retriever

CHUNKS = [
    {"chunk_id": "covidqa:1#0", "doc_id": "covidqa:1",
     "text": "Mother-to-child transmission (MTCT) is the main cause of HIV-1 infection in children worldwide."},
    {"chunk_id": "covidqa:2#0", "doc_id": "covidqa:2",
     "text": "The receptor ACE2 mediates entry of SARS-CoV-2 into host cells."},
    {"chunk_id": "covidqa:3#0", "doc_id": "covidqa:3", "text": "Fever and dry cough are the most common symptoms."},
]


def toolbox():
    return QAToolbox(retrievers={"medical": BM25Retriever(CHUNKS)}, k=2)


def test_grounding_score():
    assert grounding_score("Mother-to-child transmission", CHUNKS[0]["text"]) == 1.0
    assert grounding_score("contaminated blood transfusions", CHUNKS[0]["text"]) == 0.0


def test_search_records_trace_and_rejects_unknown_collection():
    box = toolbox()
    out = box.search("main cause of HIV-1 infection in children", "medical")
    assert out.startswith("[covidqa:1#0]")
    assert box.trace[-1]["chunk_ids"][0] == "covidqa:1#0"
    assert "Unknown collection" in box.search("x", "wikipedia")


def test_agent_full_loop_with_grounding_check():
    model = ScriptedModel([
        {"tool": "search_documents", "input": {"query": "main cause HIV-1 infection children", "collection": "medical"}},
        {"tool": "check_grounding", "input": {"answer": "Mother-to-child transmission", "chunk_id": "covidqa:1#0"}},
        {"tool": "FinalAnswer", "input": {"answer": "Mother-to-child transmission", "chunk_id": "covidqa:1#0",
                                          "collection": "medical"}},
    ])
    out = QAAgent(toolbox(), model=model).answer("What is the main cause of HIV-1 infection in children?", "medical")
    assert out["answer"] == "Mother-to-child transmission"
    assert out["grounded"] and not out["guardrail_overrode"]
    assert [t["tool"] for t in out["trace"]] == ["search", "check"]
    assert out["input_tokens"] > 0


def test_tool_call_cap_stops_a_runaway_search_loop():
    """B6 trial: one unanswerable question made the agent search 86 times. The cap must stop it and the
    answer must fall back to "I don't know"."""
    model = ScriptedModel([{"tool": "search_documents", "input": {"query": "those religions", "collection": "medical"}}
                           for _ in range(40)]
                          + [{"tool": "FinalAnswer", "input": {"answer": "I don't know"}}])
    out = QAAgent(toolbox(), model=model, max_tool_calls=5).answer("Which areas practiced those religions?", "medical")
    assert out["tool_limit_hit"]
    assert out["searches"] <= 5 and model.i < 20  # stopped early, did not run all 40 scripted searches
    assert out["answer"] == "I don't know"


class FailingModel(ScriptedModel):
    """Raises an error Bedrock returned in B6 ('Model produced invalid sequence as part of ToolUse', or
    ModelErrorException 'try again') for the first `fail_times` model calls, then acts like ScriptedModel."""

    def __init__(self, turns, fail_times, code="modelStreamErrorException"):
        super().__init__(turns)
        self.fail_times, self.attempts, self.code = fail_times, 0, code

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": self.code,
                                         "Message": "Model produced invalid sequence as part of ToolUse."}},
                              "ConverseStream")
        async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
            yield event


GOOD_TURNS = [
    {"tool": "search_documents", "input": {"query": "main cause HIV-1 infection children", "collection": "medical"}},
    {"tool": "FinalAnswer", "input": {"answer": "Mother-to-child transmission", "chunk_id": "covidqa:1#0"}},
]


def test_one_model_stream_error_is_retried():
    out = QAAgent(toolbox(), model=FailingModel(GOOD_TURNS, fail_times=1)).answer("What causes HIV-1 in children?", "medical")
    assert out["answer"] == "Mother-to-child transmission" and out["error"] is None


def test_model_error_exception_is_retried_up_to_three_attempts():
    ok = QAAgent(toolbox(), model=FailingModel(GOOD_TURNS, 2, code="ModelErrorException")).answer("What causes HIV-1?", "medical")
    assert ok["answer"] == "Mother-to-child transmission" and ok["error"] is None
    bad = QAAgent(toolbox(), model=FailingModel(GOOD_TURNS, 3, code="ModelErrorException")).answer("What causes HIV-1?", "medical")
    assert bad["answer"] == "I don't know" and bad["error"]


def test_answer_longer_than_max_tokens_abstains_without_retrying():
    """B6 full run: MaxTokensReachedException stopped the whole run on one long answer."""
    from strands.types.exceptions import MaxTokensReachedException

    class TooLong(ScriptedModel):
        calls = 0

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            TooLong.calls += 1
            raise MaxTokensReachedException("Model stopped generating due to maximum token limit.")
            yield  # pragma: no cover

    out = QAAgent(toolbox(), model=TooLong([])).answer("q?", "medical")
    assert out["answer"] == "I don't know" and out["error"].startswith("max_tokens")
    assert TooLong.calls == 1  # not retried


def test_repeated_stream_errors_abstain_and_keep_the_error():
    out = QAAgent(toolbox(), model=FailingModel(GOOD_TURNS, fail_times=99)).answer("What causes HIV-1 in children?", "medical")
    assert out["answer"] == "I don't know" and "invalid sequence" in out["error"]
    assert out["input_tokens"] == 0


def test_other_bedrock_errors_are_not_swallowed():
    """Only the invalid-tool-use error is retried; e.g. an access error must stop the run, not become answers."""
    from botocore.exceptions import ClientError

    class Denied(ScriptedModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "ConverseStream")
            yield  # pragma: no cover

    with pytest.raises(Exception, match="AccessDenied"):
        QAAgent(toolbox(), model=Denied([])).answer("q?", "medical")


def test_normal_question_does_not_hit_the_cap():
    model = ScriptedModel([
        {"tool": "search_documents", "input": {"query": "main cause HIV-1 infection children", "collection": "medical"}},
        {"tool": "FinalAnswer", "input": {"answer": "Mother-to-child transmission", "chunk_id": "covidqa:1#0"}},
    ])
    out = QAAgent(toolbox(), model=model, max_tool_calls=5).answer("What is the main cause of HIV-1?", "medical")
    assert not out["tool_limit_hit"] and out["answer"] == "Mother-to-child transmission"


def test_guardrail_blocks_ungrounded_answer():
    model = ScriptedModel([
        {"tool": "search_documents", "input": {"query": "HIV children", "collection": "medical"}},
        {"tool": "FinalAnswer", "input": {"answer": "contaminated blood transfusions", "chunk_id": "covidqa:1#0"}},
    ])
    out = QAAgent(toolbox(), model=model).answer("What is the main cause of HIV-1 infection in children?", "medical")
    assert out["answer"] == "I don't know"
    assert out["guardrail_overrode"]
