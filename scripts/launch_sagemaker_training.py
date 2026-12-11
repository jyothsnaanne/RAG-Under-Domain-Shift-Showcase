"""Run U3 reader training as a SageMaker training job on a Spot GPU (about 70% cheaper than on-demand).

  python scripts/launch_sagemaker_training.py --train-domain squad   --role-arn <SageMaker execution role>
  python scripts/launch_sagemaker_training.py --train-domain covidqa --role-arn <...>

Prerequisite: processed data in S3 (`make data-upload` or the Glue job) at s3://<bucket>/processed/.
Uses SageMaker Python SDK v2 (pinned <3 in pyproject) and the Hugging Face training container.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-domain", choices=["squad", "covidqa"], required=True)
    p.add_argument("--init-from-s3", default=None, help="s3:// URI of a model.tar.gz to continue from (Exp 2c)")
    p.add_argument("--bucket", required=True)
    p.add_argument("--role-arn", required=True)
    p.add_argument("--instance-type", default="ml.g5.xlarge")
    p.add_argument("--epochs", default="2")
    p.add_argument("--no-spot", action="store_true")
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()

    from sagemaker.huggingface import HuggingFace

    hyper = {"train-domain": a.train_domain, "epochs": a.epochs, "batch-size": 32}
    inputs = {"train": f"s3://{a.bucket}/processed/"}
    if a.init_from_s3:
        inputs["init"] = a.init_from_s3
        hyper["init-from"] = "/opt/ml/input/data/init"
    spot = not a.no_spot
    est = HuggingFace(
        entry_point="rds/reader/train_reader.py", source_dir="src",
        role=a.role_arn, instance_type=a.instance_type, instance_count=1,
        transformers_version="4.56.2", pytorch_version="2.8.0", py_version="py312",
        hyperparameters=hyper, base_job_name=f"rds-reader-{a.train_domain}",
        use_spot_instances=spot, max_run=3 * 3600, max_wait=6 * 3600 if spot else None,
        output_path=f"s3://{a.bucket}/models/", environment={"PYTHONPATH": "/opt/ml/code"},
        tags=[{"Key": "project", "Value": "rag-domain-shift"}],
    )
    est.fit(inputs, wait=a.wait)
    print("training job:", est.latest_training_job.name)
    print("model artifact (when finished):", f"s3://{a.bucket}/models/{est.latest_training_job.name}/output/model.tar.gz")


if __name__ == "__main__":
    main()
