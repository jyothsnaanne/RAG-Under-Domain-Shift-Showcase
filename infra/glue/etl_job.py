"""AWS Glue Python-shell job: raw JSON in S3 -> processed JSONL + Knowledge Base objects in S3.

Job arguments (set by the CDK stack): --BUCKET <data bucket>
Reads   s3://BUCKET/raw/*.json
Writes  s3://BUCKET/processed/{squad,covidqa}/*.jsonl
        s3://BUCKET/kb/<domain>/<split>/<chunk>.txt (+ .metadata.json)  <- Knowledge Base data source
The transformation logic is the same module that runs locally (rds.data.etl), shipped as --extra-py-files.
"""
import json
import sys
import tempfile
from pathlib import Path

import boto3
from awsglue.utils import getResolvedOptions

from rds.data.etl import build
from rds.retrieval.bedrock_kb import chunk_to_s3_objects

args = getResolvedOptions(sys.argv, ["BUCKET"])
bucket = args["BUCKET"]
s3 = boto3.client("s3")

with tempfile.TemporaryDirectory() as tmp:
    raw, out = Path(tmp) / "raw", Path(tmp) / "processed"
    raw.mkdir()
    for name in ("train-v1.1.json", "dev-v1.1.json", "COVID-QA.json"):
        s3.download_file(bucket, f"raw/{name}", str(raw / name))
    report = build(raw, out)
    for f in out.rglob("*.json*"):
        s3.upload_file(str(f), bucket, f"processed/{f.relative_to(out)}")
    n = 0
    for domain in ("squad", "covidqa"):
        for line in (out / domain / "chunks.jsonl").open():
            chunk = json.loads(line)
            if chunk["split"] != "test":  # only the evaluation collections are indexed
                continue
            key, body, mkey, meta = chunk_to_s3_objects(chunk)
            s3.put_object(Bucket=bucket, Key=key, Body=body.encode())
            s3.put_object(Bucket=bucket, Key=mkey, Body=meta.encode())
            n += 1
    print(json.dumps({"etl_report": report, "kb_objects": n}))
