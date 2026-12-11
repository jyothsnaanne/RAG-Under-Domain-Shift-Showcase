#!/usr/bin/env python3
"""CDK app. Deploy:  cd infra && cdk deploy        (values come from infra/deploy.local.json, see the example file)
Or on the command line:  cdk deploy -c region=us-east-2 -c budgetEmail=you@example.com -c budgetUsd=1
Tear down:          cdk destroy   (removes every billable resource; NFR-6)"""
from pathlib import Path

import aws_cdk as cdk
from stacks.local_config import load_local_config
from stacks.rag_stack import RagDomainShiftStack

app = cdk.App()
local = load_local_config(Path(__file__).with_name("deploy.local.json"))   # git-ignored; command-line -c wins


def setting(name: str):
    return app.node.try_get_context(name) or local.get(name)


RagDomainShiftStack(
    app, "RagDomainShift",
    budget_email=setting("budgetEmail"),
    budget_usd=float(setting("budgetUsd") or 25),
    generation_model_id=setting("modelId") or "us.amazon.nova-lite-v1:0",
    agent_runtime_arn=setting("agentRuntimeArn"),
    env=cdk.Environment(region=setting("region") or "us-east-1"),
)
cdk.Tags.of(app).add("project", "rag-domain-shift")
app.synth()
