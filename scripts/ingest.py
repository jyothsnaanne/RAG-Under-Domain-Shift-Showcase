"""Bolt B4 data flow on AWS, after `cdk deploy`:
upload raw JSON -> run the Glue ETL job -> start Knowledge Base ingestion -> wait until indexed.

  python scripts/ingest.py --stack RagDomainShift
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import boto3


def outputs(stack: str, region: str | None) -> dict:
    cf = boto3.client("cloudformation", region_name=region)
    return {o["OutputKey"]: o["OutputValue"] for o in cf.describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]}


def wait(fn, done, failed, what: str, every: int = 15):
    while True:
        state = fn()
        print(f"  {what}: {state}")
        if state in done:
            return
        if state in failed:
            raise RuntimeError(f"{what} ended in {state}")
        time.sleep(every)


def wheel_key(extra_py_files: str, bucket: str) -> str:
    """S3 key the Glue job expects the rds wheel at (from its --extra-py-files argument)."""
    prefix = f"s3://{bucket}/"
    if not extra_py_files.startswith(prefix):
        raise ValueError(f"Glue job reads its wheel from {extra_py_files}, not from bucket {bucket}")
    return extra_py_files[len(prefix):]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stack", default="RagDomainShift")
    p.add_argument("--raw-dir", default="data/raw", type=Path)
    p.add_argument("--region", default=None)
    a = p.parse_args()
    o = outputs(a.stack, a.region)
    bucket, job, kb, ds = o["DataBucketName"], o["GlueJobName"], o["KnowledgeBaseId"], o["DataSourceId"]

    s3 = boto3.client("s3", region_name=a.region)
    for name in ("train-v1.1.json", "dev-v1.1.json", "COVID-QA.json"):
        print(f"upload {name}")
        s3.upload_file(str(a.raw_dir / name), bucket, f"raw/{name}")

    glue = boto3.client("glue", region_name=a.region)
    key = wheel_key(glue.get_job(JobName=job)["Job"]["DefaultArguments"]["--extra-py-files"], bucket)
    wheel = Path("dist") / Path(key).name
    if not wheel.exists():
        raise SystemExit(f"{wheel} not found: build it with `python -m pip wheel . -w dist --no-deps`")
    print(f"upload {wheel.name} (rds package for the Glue job)")
    s3.upload_file(str(wheel), bucket, key)
    run_id = glue.start_job_run(JobName=job)["JobRunId"]
    wait(lambda: glue.get_job_run(JobName=job, RunId=run_id)["JobRun"]["JobRunState"],
         {"SUCCEEDED"}, {"FAILED", "ERROR", "TIMEOUT", "STOPPED"}, "Glue ETL")

    agent = boto3.client("bedrock-agent", region_name=a.region)
    ing = agent.start_ingestion_job(knowledgeBaseId=kb, dataSourceId=ds)["ingestionJob"]["ingestionJobId"]
    wait(lambda: agent.get_ingestion_job(knowledgeBaseId=kb, dataSourceId=ds, ingestionJobId=ing)["ingestionJob"]["status"],
         {"COMPLETE"}, {"FAILED", "STOPPED"}, "KB ingestion", every=30)
    stats = agent.get_ingestion_job(knowledgeBaseId=kb, dataSourceId=ds, ingestionJobId=ing)["ingestionJob"]["statistics"]
    print("indexed:", stats)
    print(f"\nNext: python scripts/run_retrieval_eval.py --retriever bedrock_kb --kb-id {kb}")


if __name__ == "__main__":
    main()
