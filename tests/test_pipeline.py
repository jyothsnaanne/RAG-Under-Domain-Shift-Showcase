import json

import pytest
from fakes import FakeAgentRuntime, FakeBedrockRuntime, FakeSageMakerRuntime

from rds.data.etl import Document, Question, chunk_document, link_gold_chunks, question_type, stratified_sample
from rds.evaluation.metrics import exact_match, token_f1
from rds.evaluation.runner import RunSpec, plan, predict, score
from rds.generative.bedrock_rag import BedrockRAG
from rds.generative.prompts import build_messages, is_abstention, parse_answer
from rds.observability import emf_record
from rds.reader.extractive import SageMakerReader
from rds.retrieval.base import Passage
from rds.retrieval.bedrock_kb import BedrockKBRetriever, chunk_to_s3_objects
from rds.retrieval.bm25 import BM25Retriever


# ---------- U1 data ----------
def test_question_type():
    assert question_type("Whose idea was it?") == "who"
    assert question_type("In what year?") == "what"
    assert question_type("Name the river.") == "other"


def test_chunking_keeps_offsets_and_overlap():
    text = " ".join(f"w{i}" for i in range(500))
    doc = Document("d:1", "covidqa", "test", "", text)
    chunks = chunk_document(doc, max_words=200, overlap_words=50)
    assert [len(c.text.split()) for c in chunks] == [200, 200, 200]
    assert all(doc.text[c.start:c.end] == c.text for c in chunks)
    assert chunks[1].text.split()[0] == "w150"  # 50-word overlap


def test_gold_chunk_linking():
    text = " ".join(f"w{i}" for i in range(300))
    doc = Document("d:1", "covidqa", "test", "", text)
    chunks = chunk_document(doc, 200, 50)
    start = text.index("w250")
    q = Question("q", "covidqa", "test", "d:1", "?", ["w250 w251"], [start], "what")
    link_gold_chunks([q], {"d:1": chunks})
    assert q.gold_chunk_ids == ["d:1#1"]


def test_stratified_sample_keeps_mix():
    qs = [Question(str(i), "s", "test", "d", "?", ["a"], [0], "what" if i < 80 else "who") for i in range(100)]
    s = stratified_sample(qs, 10)
    assert len(s) == 10 and sum(q.qtype == "who" for q in s) == 2


# ---------- U2 retrieval ----------
CHUNKS = [{"chunk_id": f"c#{i}", "doc_id": f"d{i}", "text": t} for i, t in enumerate([
    "Paris is the capital of France.", "The ACE2 receptor binds the spike protein.", "Rome is in Italy."])]


def test_bm25_ranks_relevant_chunk_first():
    assert BM25Retriever(CHUNKS).search("Which receptor binds spike?", k=1)[0].chunk_id == "c#1"


def test_bedrock_kb_retriever_filters_by_domain_and_maps_ids():
    fake = FakeAgentRuntime([{"content": {"text": "x"}, "score": 0.7,
                              "metadata": {"chunk_id": "covidqa:1#0", "doc_id": "covidqa:1"}}])
    r = BedrockKBRetriever("KB123", "covidqa", client=fake).search("q", k=3)
    assert r[0].chunk_id == "covidqa:1#0"
    cfg = fake.calls[0]["retrievalConfiguration"]["vectorSearchConfiguration"]
    assert cfg["numberOfResults"] == 3
    assert {"equals": {"key": "domain", "value": "covidqa"}} in cfg["filter"]["andAll"]


def test_chunk_to_s3_objects():
    key, _body, mkey, meta = chunk_to_s3_objects({"chunk_id": "covidqa:630#2", "doc_id": "covidqa:630",
                                                 "domain": "covidqa", "split": "test", "text": "hello"})
    assert key == "kb/covidqa/test/covidqa_630-2.txt" and mkey == key + ".metadata.json"
    assert json.loads(meta)["metadataAttributes"]["chunk_id"] == "covidqa:630#2"


# ---------- U3 reader (SageMaker client) ----------
def test_sagemaker_reader_picks_highest_score():
    fake = FakeSageMakerRuntime({"p1": ("Paris", 0.2), "p2": ("ACE2", 0.9)})
    r = SageMakerReader("ep", client=fake).answer("q", [Passage("a", "d", "p1", 1), Passage("b", "d", "p2", 1)])
    assert (r.text, r.chunk_id) == ("ACE2", "b")


# ---------- U4 generative ----------
def test_prompt_parsing_and_abstention():
    assert parse_answer("<answer> ACE2 </answer><source>[2]</source>") == ("ACE2", 2)
    assert parse_answer("ACE2") == ("ACE2", None)
    assert is_abstention("I don't know.")


def test_messages_contain_few_shot_then_question():
    msgs = build_messages("Q?", [Passage("c", "d", "text", 1)], [{"passage": "p", "question": "q", "answer": "a"}])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert "[1] text" in msgs[-1]["content"][0]["text"]


def test_bedrock_rag_maps_source_and_cost():
    fake = FakeBedrockRuntime("<answer>the ACE2 receptor</answer><source>1</source>", 1000, 10)
    rag = BedrockRAG(BM25Retriever(CHUNKS), examples=[], client=fake)
    out = rag.answer("Which receptor binds the spike protein?")
    assert out.answer == "the ACE2 receptor" and out.source_chunk_id == "c#1"
    assert fake.calls[0]["inferenceConfig"]["temperature"] == 0.0
    assert abs(out.cost_usd - (1.0 * 0.00006 + 0.01 * 0.00024)) < 1e-12


# ---------- U6 evaluation ----------
def test_squad_metrics():
    assert exact_match("The Eiffel Tower!", ["eiffel tower"]) == 1.0
    assert round(token_f1("in Paris France", ["Paris"]), 3) == 0.5


def test_plan_matches_proposal_design():
    ids = [s.run_id for s in plan(["exp1", "exp2"], ["extractive", "rag"], "bm25", {"squad", "covidqa"})]
    assert "exp1__extractive__train-squad__test-covidqa__bm25" in ids
    assert "exp2__extractive__train-covidqa__test-covidqa__bm25" in ids
    assert not any("exp1" in i and "train-covidqa" in i for i in ids)  # domain B unseen in Exp 1


def test_predict_is_resumable_and_scores(tmp_path):
    qs = [{"qid": "1", "qtype": "what", "question": "?", "answers": ["ACE2"], "gold_chunk_ids": ["c#1"]},
          {"qid": "2", "qtype": "who", "question": "?", "answers": ["Paris"], "gold_chunk_ids": ["c#0"]}]
    calls = []

    def fn(q):
        calls.append(q["qid"])
        return {"pred": q["answers"][0] if q["qid"] == "1" else "Rome", "retrieved_ids": ["c#1"]}

    spec = RunSpec("exp1", "lexical", "none", "covidqa", "bm25")
    path = predict(spec, qs[:1], fn, tmp_path)
    predict(spec, qs, fn, tmp_path)
    assert calls == ["1", "2"]  # question 1 not re-run
    s = score(path)
    assert s["exact_match"] == 50.0 and s["errors"] == {"retrieval_miss": 1, "answer_error": 0}


def test_predict_and_score_roundtrip_non_ascii_text(tmp_path):
    """Windows opens text files as cp1252 unless told otherwise; real answers contain characters such as
    'ō' or '≥' (this crashed scoring on a full run)."""
    answer = "Tōkyō ≥ 5 µm ś\u008d"
    qs = [{"qid": "1", "qtype": "what", "question": "?", "answers": [answer], "gold_chunk_ids": ["c#1"]}]
    spec = RunSpec("exp1", "lexical", "none", "squad", "bm25")
    path = predict(spec, qs, lambda q: {"pred": answer, "retrieved_ids": ["c#1"]}, tmp_path)
    predict(spec, qs, lambda q: pytest.fail("must resume, not recompute"), tmp_path)  # resume path reads the file too
    assert score(path)["exact_match"] == 100.0


# ---------- observability ----------
def test_emit_metrics_prints_only_in_lambda_or_with_the_agentcore_flag(monkeypatch, capsys):
    """B9: the agent's metrics never reached CloudWatch because nothing set RDS_EMF_STDOUT in the container."""
    from rds.observability import emit_metrics

    for var in ("AWS_LAMBDA_FUNCTION_NAME", "RDS_EMF_STDOUT", "RDS_METRICS_FILE"):
        monkeypatch.delenv(var, raising=False)
    emit_metrics("NS", {"System": "agentic_rag"}, {"CostUSD": 0.001})
    assert capsys.readouterr().out == ""  # dropped: the failure mode seen on AgentCore
    monkeypatch.setenv("RDS_EMF_STDOUT", "1")
    emit_metrics("NS", {"System": "agentic_rag"}, {"CostUSD": 0.001})
    line = json.loads(capsys.readouterr().out)
    assert line["_aws"]["CloudWatchMetrics"][0]["Namespace"] == "NS" and line["System"] == "agentic_rag"
    monkeypatch.delenv("RDS_EMF_STDOUT")
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "fn")
    emit_metrics("NS", {"System": "bedrock_rag"}, {"CostUSD": 0.001})
    assert "bedrock_rag" in capsys.readouterr().out



def test_emf_record_shape():
    rec = emf_record("NS", {"System": "rag"}, {"LatencyMs": 12.0, "CostUSD": 0.001})
    m = rec["_aws"]["CloudWatchMetrics"][0]
    assert m["Namespace"] == "NS" and m["Dimensions"] == [["System"]] and rec["LatencyMs"] == 12.0


# ---------- U7 API ----------
def test_api_handler_validation_and_rag_path(monkeypatch):
    from rds.api import handler as h

    assert h.handler({"body": "not json"}, None)["statusCode"] == 400
    assert h.handler({"body": json.dumps({"question": ""})}, None)["statusCode"] == 400
    assert h.handler({"body": json.dumps({"question": "q", "system": "agent"})}, None)["statusCode"] == 501
    fake = FakeBedrockRuntime("<answer>ACE2</answer><source>1</source>")
    monkeypatch.setitem(h._rag_cache, "covidqa", BedrockRAG(BM25Retriever(CHUNKS), [], client=fake))
    resp = h.handler({"body": json.dumps({"question": "Which receptor binds spike?", "collection": "medical"})}, None)
    body = json.loads(resp["body"])
    assert resp["statusCode"] == 200 and body["answer"] == "ACE2" and body["sources"][0]["chunk_id"] == "c#1"


def test_api_handler_forwards_trace_flag_and_reports_failures_readably(monkeypatch):
    from rds.api import handler as h

    monkeypatch.setenv("AGENT_RUNTIME_ARN", "arn:aws:bedrock-agentcore:us-east-2:111111111111:runtime/x")
    seen = {}

    def fake_agent(question, collection, include_trace=False):
        seen["include_trace"] = include_trace
        return {"answer": "ACE2", "trace": [{"tool": "search"}]}

    monkeypatch.setattr(h, "_agent", fake_agent)
    call = {"body": json.dumps({"question": "Which receptor?", "system": "agent", "include_trace": True})}
    assert json.loads(h.handler(call, None)["body"])["trace"] == [{"tool": "search"}] and seen["include_trace"] is True
    h.handler({"body": json.dumps({"question": "Which receptor?", "system": "agent"})}, None)
    assert seen["include_trace"] is False  # off unless asked for

    def boom(*a, **k):
        raise RuntimeError("secret details")

    monkeypatch.setattr(h, "_agent", boom)
    resp = h.handler(call, None)
    assert resp["statusCode"] == 502 and "RuntimeError" in resp["body"] and "secret details" not in resp["body"]
