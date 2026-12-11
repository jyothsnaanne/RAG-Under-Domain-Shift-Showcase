"""U7: CDK assertions. Security and cost rules are checked on the synthesized template."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("aws_cdk")
from aws_cdk import App, Environment
from aws_cdk.assertions import Match, Template

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infra"))


@pytest.fixture(scope="module")
def template():
    if not list((ROOT / "dist").glob("rds-*.whl")):
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", ".", "-w", "dist", "--no-deps"], cwd=ROOT, check=True)
    from stacks.rag_stack import RagDomainShiftStack
    app = App()
    stack = RagDomainShiftStack(app, "T", budget_email="me@example.com", budget_usd=25,
                                generation_model_id="us.amazon.nova-lite-v1:0", agent_runtime_arn=None,
                                env=Environment(account="111111111111", region="us-east-1"))
    return Template.from_stack(stack)


def test_glue_wheel_has_a_valid_wheel_filename(template):
    """pip refuses '<hash>.whl' (a CDK asset name); the file must be <name>-<ver>-<tags>.whl."""
    import re
    job = next(iter(template.find_resources("AWS::Glue::Job").values()))
    url = json.dumps(job["Properties"]["DefaultArguments"]["--extra-py-files"])
    m = re.search(r"libs/([^\"]+\.whl)", url)
    assert m, url
    assert re.fullmatch(r"[A-Za-z0-9_.]+-[A-Za-z0-9_.!+]+(-\d[^-]*)?-[^-]+-[^-]+-[^-]+\.whl", m.group(1))


def test_lambda_gets_the_few_shot_examples_of_the_evaluated_system(template):
    """B9: the API's RAG path ran with no examples (FEW_SHOT_EXAMPLES unset), unlike the experiments."""
    fn = next(r for r in template.find_resources("AWS::Lambda::Function").values()
              if "KNOWLEDGE_BASE_ID" in r["Properties"].get("Environment", {}).get("Variables", {}))
    env = fn["Properties"]["Environment"]["Variables"]
    examples = json.loads(env["FEW_SHOT_EXAMPLES"])
    assert len(examples) == 3 and all({"passage", "question", "answer"} <= set(e) for e in examples)
    assert len(json.dumps(env)) < 4096  # Lambda limit for all environment variables together
    assert examples == json.loads((ROOT / "infra" / "few_shot.json").read_text(encoding="utf-8"))


def test_ingest_wheel_key_matches_glue_argument():
    sys.path.insert(0, str(ROOT / "scripts"))
    from ingest import wheel_key
    assert wheel_key("s3://b/libs/rds-0.1.0-py3-none-any.whl", "b") == "libs/rds-0.1.0-py3-none-any.whl"
    with pytest.raises(ValueError):
        wheel_key("s3://other/libs/x.whl", "b")


def test_knowledge_base_uses_s3_vectors_and_titan_v2(template):
    template.has_resource_properties("AWS::Bedrock::KnowledgeBase", {
        "StorageConfiguration": {"Type": "S3_VECTORS"},
        "KnowledgeBaseConfiguration": {"VectorKnowledgeBaseConfiguration": {
            "EmbeddingModelArn": Match.string_like_regexp("amazon.titan-embed-text-v2")}},
    })
    template.has_resource_properties("AWS::Bedrock::DataSource", {
        "VectorIngestionConfiguration": {"ChunkingConfiguration": {"ChunkingStrategy": "NONE"}}})


def test_bucket_is_private_and_tls_only(template):
    template.has_resource_properties("AWS::S3::Bucket", {"PublicAccessBlockConfiguration": {
        "BlockPublicAcls": True, "BlockPublicPolicy": True, "IgnorePublicAcls": True, "RestrictPublicBuckets": True}})
    policy = json.dumps(template.find_resources("AWS::S3::BucketPolicy"))
    assert "aws:SecureTransport" in policy


def test_no_wildcard_bedrock_or_s3vectors_permissions(template):
    for pol in template.find_resources("AWS::IAM::Policy").values():
        for st in pol["Properties"]["PolicyDocument"]["Statement"]:
            actions = st["Action"] if isinstance(st["Action"], list) else [st["Action"]]
            if any(a.startswith(("bedrock:", "s3vectors:")) for a in actions):
                assert st["Resource"] != "*", st
                assert not any(a.endswith(":*") for a in actions), st


def test_api_requires_key_and_is_throttled(template):
    template.has_resource_properties("AWS::ApiGateway::Method", {"HttpMethod": "POST", "ApiKeyRequired": True})
    template.has_resource_properties("AWS::ApiGateway::UsagePlan", {"Throttle": {"RateLimit": 2, "BurstLimit": 5}})


def test_budget_alarm_exists(template):
    template.has_resource_properties("AWS::Budgets::Budget", {"Budget": {"BudgetLimit": {"Amount": 25, "Unit": "USD"}}})


def test_nothing_is_retained_on_destroy(template):
    for r in template.to_json()["Resources"].values():
        assert r.get("DeletionPolicy") != "Retain", r["Type"]
