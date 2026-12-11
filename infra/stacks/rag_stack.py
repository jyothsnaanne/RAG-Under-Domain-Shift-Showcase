"""U7 Platform: everything the study needs on AWS, least-privilege and pay-per-use.

  S3 data lake  -> Glue ETL job -> S3 "kb/" prefix -> Bedrock Knowledge Base (Titan v2) -> S3 Vectors
  API Gateway (API key + throttling) -> Lambda /ask -> KB Retrieve + Bedrock Converse | AgentCore agent
  CloudWatch dashboard (EMF metrics), AWS Budget alarm, IAM role per component
"""
from __future__ import annotations

import json
from pathlib import Path

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_apigateway as apigw
from aws_cdk import aws_bedrock as bedrock
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_cloudwatch as cw
from aws_cdk import aws_glue as glue
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_assets as assets
from aws_cdk import aws_s3vectors as s3vectors
from constructs import Construct

ROOT = Path(__file__).resolve().parents[2]
EMBED_MODEL = "amazon.titan-embed-text-v2:0"
EMBED_DIM = 1024
METRIC_NS = "RagDomainShift"


class RagDomainShiftStack(Stack):
    def __init__(self, scope: Construct, cid: str, *, budget_email: str | None, budget_usd: float,
                 generation_model_id: str, agent_runtime_arn: str | None, **kw) -> None:
        super().__init__(scope, cid, **kw)
        base_model = generation_model_id.split(".", 1)[1] if generation_model_id[:3] in ("us.", "eu.") else generation_model_id

        # ---------------- Data lake ----------------
        bucket = s3.Bucket(self, "DataBucket", block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                           encryption=s3.BucketEncryption.S3_MANAGED, enforce_ssl=True, versioned=False,
                           removal_policy=RemovalPolicy.DESTROY, auto_delete_objects=True)

        # ---------------- Glue ETL (U1 on AWS) ----------------
        wheel = next((ROOT / "dist").glob("rds-*.whl"), None) if (ROOT / "dist").exists() else None
        if wheel is None:
            raise FileNotFoundError("Build the package first: `make wheel` (needed by the Glue job)")
        script = assets.Asset(self, "GlueScript", path=str(ROOT / "infra" / "glue" / "etl_job.py"))
        glue_role = iam.Role(self, "GlueRole", assumed_by=iam.ServicePrincipal("glue.amazonaws.com"),
                             managed_policies=[iam.ManagedPolicy.from_aws_managed_policy_name(
                                 "service-role/AWSGlueServiceRole")])
        bucket.grant_read_write(glue_role)
        script.grant_read(glue_role)
        # The wheel is NOT a CDK asset: assets are stored as "<hash>.whl", which pip rejects
        # ("not a valid wheel filename"). scripts/ingest.py uploads dist/<wheel> to this key instead.
        wheel_key = f"libs/{wheel.name}"
        glue_job = glue.CfnJob(
            self, "EtlJob", name="rag-domain-shift-etl", role=glue_role.role_arn, max_capacity=0.0625,
            command=glue.CfnJob.JobCommandProperty(name="pythonshell", python_version="3.9",
                                                   script_location=script.s3_object_url),
            default_arguments={"--BUCKET": bucket.bucket_name,
                               "--extra-py-files": bucket.s3_url_for_object(wheel_key)},
            timeout=30)

        # ---------------- Vector store: S3 Vectors (ADR-001) ----------------
        vbucket = s3vectors.CfnVectorBucket(self, "VectorBucket")
        vindex = s3vectors.CfnIndex(
            self, "VectorIndex", vector_bucket_arn=vbucket.attr_vector_bucket_arn, index_name="rds-chunks",
            data_type="float32", dimension=EMBED_DIM, distance_metric="cosine",
            metadata_configuration=s3vectors.CfnIndex.MetadataConfigurationProperty(
                non_filterable_metadata_keys=["AMAZON_BEDROCK_TEXT"]))

        # ---------------- Bedrock Knowledge Base ----------------
        embed_arn = f"arn:aws:bedrock:{self.region}::foundation-model/{EMBED_MODEL}"
        kb_role = iam.Role(self, "KnowledgeBaseRole", assumed_by=iam.ServicePrincipal(
            "bedrock.amazonaws.com", conditions={"StringEquals": {"aws:SourceAccount": self.account}}))
        kb_role.add_to_policy(iam.PolicyStatement(actions=["bedrock:InvokeModel"], resources=[embed_arn]))
        kb_role.add_to_policy(iam.PolicyStatement(actions=["s3:GetObject"], resources=[bucket.arn_for_objects("kb/*")]))
        kb_role.add_to_policy(iam.PolicyStatement(actions=["s3:ListBucket"], resources=[bucket.bucket_arn],
                                                  conditions={"StringLike": {"s3:prefix": ["kb/*"]}}))
        kb_role.add_to_policy(iam.PolicyStatement(
            actions=["s3vectors:PutVectors", "s3vectors:GetVectors", "s3vectors:DeleteVectors",
                     "s3vectors:QueryVectors", "s3vectors:GetIndex"],
            resources=[vindex.attr_index_arn]))

        kb = bedrock.CfnKnowledgeBase(
            self, "KnowledgeBase", name="rag-domain-shift-kb", role_arn=kb_role.role_arn,
            knowledge_base_configuration=bedrock.CfnKnowledgeBase.KnowledgeBaseConfigurationProperty(
                type="VECTOR",
                vector_knowledge_base_configuration=bedrock.CfnKnowledgeBase.VectorKnowledgeBaseConfigurationProperty(
                    embedding_model_arn=embed_arn,
                    embedding_model_configuration=bedrock.CfnKnowledgeBase.EmbeddingModelConfigurationProperty(
                        bedrock_embedding_model_configuration=bedrock.CfnKnowledgeBase.BedrockEmbeddingModelConfigurationProperty(
                            dimensions=EMBED_DIM, embedding_data_type="FLOAT32")))),
            storage_configuration=bedrock.CfnKnowledgeBase.StorageConfigurationProperty(
                type="S3_VECTORS",
                s3_vectors_configuration=bedrock.CfnKnowledgeBase.S3VectorsConfigurationProperty(
                    index_arn=vindex.attr_index_arn)))
        kb.node.add_dependency(kb_role)

        data_source = bedrock.CfnDataSource(
            self, "KbDataSource", knowledge_base_id=kb.attr_knowledge_base_id, name="chunks",
            data_deletion_policy="DELETE",
            data_source_configuration=bedrock.CfnDataSource.DataSourceConfigurationProperty(
                type="S3", s3_configuration=bedrock.CfnDataSource.S3DataSourceConfigurationProperty(
                    bucket_arn=bucket.bucket_arn, inclusion_prefixes=["kb/"])),
            # chunks are pre-made by the ETL so BM25 and vector search index identical units (ADR-003)
            vector_ingestion_configuration=bedrock.CfnDataSource.VectorIngestionConfigurationProperty(
                chunking_configuration=bedrock.CfnDataSource.ChunkingConfigurationProperty(chunking_strategy="NONE")))

        # ---------------- Generation permissions (shared by Lambda and the agent) ----------------
        def generation_statements() -> list[iam.PolicyStatement]:
            return [
                iam.PolicyStatement(actions=["bedrock:Retrieve"], resources=[kb.attr_knowledge_base_arn]),
                iam.PolicyStatement(
                    actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                    resources=[f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/{generation_model_id}",
                               f"arn:aws:bedrock:*::foundation-model/{base_model}"]),
            ]

        # ---------------- AgentCore Runtime execution role (U5) ----------------
        agent_role = iam.Role(self, "AgentCoreRole", assumed_by=iam.ServicePrincipal(
            "bedrock-agentcore.amazonaws.com", conditions={"StringEquals": {"aws:SourceAccount": self.account}}))
        for st in generation_statements():
            agent_role.add_to_policy(st)
        agent_role.add_to_policy(iam.PolicyStatement(
            actions=["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"],
            resources=[f"arn:aws:ecr:{self.region}:{self.account}:repository/bedrock-agentcore-*"]))
        agent_role.add_to_policy(iam.PolicyStatement(actions=["ecr:GetAuthorizationToken"], resources=["*"]))
        agent_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
            resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/bedrock-agentcore/runtimes/*"]))
        agent_role.add_to_policy(iam.PolicyStatement(
            actions=["xray:PutTraceSegments", "xray:PutTelemetryRecords"], resources=["*"]))
        agent_role.add_to_policy(iam.PolicyStatement(
            actions=["cloudwatch:PutMetricData"], resources=["*"],
            conditions={"StringEquals": {"cloudwatch:namespace": ["bedrock-agentcore", METRIC_NS]}}))

        # ---------------- API: Lambda + API Gateway (U7) ----------------
        # The few-shot examples of the evaluated RAG system (scripts/make_demo_examples.py). Without them the
        # demo would answer with a different prompt than the one that was measured, so a missing file is an error.
        few_shot_file = ROOT / "infra" / "few_shot.json"
        if not few_shot_file.exists():
            raise FileNotFoundError("Create the demo examples first: `python scripts/make_demo_examples.py`")
        few_shot = json.dumps(json.loads(few_shot_file.read_text(encoding="utf-8")), separators=(",", ":"))
        fn = lambda_.Function(
            self, "AskFunction", runtime=lambda_.Runtime.PYTHON_3_12, architecture=lambda_.Architecture.ARM_64,
            handler="rds.api.handler.handler",
            code=lambda_.Code.from_asset(str(ROOT / "src"), exclude=[
                "**/__pycache__", "*.egg-info", ".bedrock_agentcore", ".bedrock_agentcore.yaml", ".dockerignore",
                "requirements-agent.txt"]),  # AgentCore deploy files stay out of the Lambda package
            memory_size=512, timeout=Duration.seconds(60),
            log_group=logs.LogGroup(self, "AskLogs", retention=logs.RetentionDays.TWO_WEEKS,
                                    removal_policy=RemovalPolicy.DESTROY),
            environment={"KNOWLEDGE_BASE_ID": kb.attr_knowledge_base_id, "MODEL_ID": generation_model_id,
                         "FEW_SHOT_EXAMPLES": few_shot,
                         **({"AGENT_RUNTIME_ARN": agent_runtime_arn} if agent_runtime_arn else {})})
        for st in generation_statements():
            fn.add_to_role_policy(st)
        if agent_runtime_arn:
            fn.add_to_role_policy(iam.PolicyStatement(actions=["bedrock-agentcore:InvokeAgentRuntime"],
                                                      resources=[agent_runtime_arn, f"{agent_runtime_arn}/*"]))

        api = apigw.RestApi(self, "Api", rest_api_name="rag-domain-shift",
                            cloud_watch_role_removal_policy=RemovalPolicy.DESTROY,
                            deploy_options=apigw.StageOptions(throttling_rate_limit=2, throttling_burst_limit=5,
                                                              metrics_enabled=True))
        api.root.add_resource("ask").add_method("POST", apigw.LambdaIntegration(fn), api_key_required=True)
        key = api.add_api_key("DemoKey")
        plan = api.add_usage_plan("DemoPlan", throttle=apigw.ThrottleSettings(rate_limit=2, burst_limit=5),
                                  quota=apigw.QuotaSettings(limit=500, period=apigw.Period.DAY))
        plan.add_api_key(key)
        plan.add_api_stage(stage=api.deployment_stage)

        # ---------------- Observability: CloudWatch dashboard (LLMOps) ----------------
        def m(name: str, system: str, stat: str) -> cw.Metric:
            return cw.Metric(namespace=METRIC_NS, metric_name=name, statistic=stat, period=Duration.minutes(5),
                             dimensions_map={"System": system, "Model": generation_model_id}, label=f"{system} {stat}")

        systems = ["bedrock_rag", "agentic_rag"]
        dash = cw.Dashboard(self, "Dashboard", dashboard_name="rag-domain-shift")
        dash.add_widgets(
            cw.GraphWidget(title="Latency (ms)", width=12,
                           left=[m("LatencyMs", s, st) for s in systems for st in ("p50", "p95")]),
            cw.GraphWidget(title="Estimated cost (USD)", width=12, left=[m("CostUSD", s, "Sum") for s in systems]),
            cw.GraphWidget(title="Tokens", width=12,
                           left=[m(n, s, "Sum") for s in systems for n in ("InputTokens", "OutputTokens")]),
            cw.GraphWidget(title="Agent tool calls and retries", width=12,
                           left=[m("ToolCalls", "agentic_rag", "Average"), m("Retries", "agentic_rag", "Sum")]),
            cw.GraphWidget(title="Lambda errors / throttles", width=12,
                           left=[fn.metric_errors(), fn.metric_throttles()]),
        )
        cw.Alarm(self, "LambdaErrors", metric=fn.metric_errors(period=Duration.minutes(5)),
                 threshold=5, evaluation_periods=1, alarm_description="More than 5 /ask errors in 5 minutes")

        # ---------------- Cost guardrail: AWS Budget ----------------
        if budget_email:
            subs = [budgets.CfnBudget.SubscriberProperty(subscription_type="EMAIL", address=budget_email)]
            budgets.CfnBudget(
                self, "Budget",
                budget=budgets.CfnBudget.BudgetDataProperty(
                    budget_type="COST", time_unit="MONTHLY", budget_name="rag-domain-shift",
                    budget_limit=budgets.CfnBudget.SpendProperty(amount=budget_usd, unit="USD"),
                    cost_filters={"TagKeyValue": ["user:project$rag-domain-shift"]}),
                notifications_with_subscribers=[
                    budgets.CfnBudget.NotificationWithSubscribersProperty(
                        notification=budgets.CfnBudget.NotificationProperty(
                            comparison_operator="GREATER_THAN", notification_type=t, threshold=th,
                            threshold_type="PERCENTAGE"), subscribers=subs)
                    for t, th in (("ACTUAL", 50), ("ACTUAL", 80), ("FORECASTED", 100))])

        # ---------------- Outputs ----------------
        for name, value in {
            "DataBucketName": bucket.bucket_name, "KnowledgeBaseId": kb.attr_knowledge_base_id,
            "DataSourceId": data_source.attr_data_source_id, "GlueJobName": glue_job.name,
            "AgentCoreRoleArn": agent_role.role_arn, "ApiUrl": api.url + "ask", "ApiKeyId": key.key_id,
        }.items():
            CfnOutput(self, name, value=value)
