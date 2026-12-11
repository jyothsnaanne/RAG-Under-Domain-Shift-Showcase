"""CloudWatch Embedded Metric Format (EMF).

Printing one JSON line in EMF to stdout is enough: in Lambda and AgentCore Runtime the log line
becomes CloudWatch metrics automatically, with no extra API calls. Lambda is detected by itself
(AWS_LAMBDA_FUNCTION_NAME). **AgentCore Runtime is not detected: deploy the agent with
`--env RDS_EMF_STDOUT=1`**, otherwise its metrics are silently dropped (this happened in B6; found in B9).
Locally the lines go to a file when RDS_METRICS_FILE is set, and are dropped otherwise.
"""
from __future__ import annotations

import json
import os
import sys
import time

_UNITS = {"LatencyMs": "Milliseconds", "InputTokens": "Count", "OutputTokens": "Count",
          "CostUSD": "None", "ToolCalls": "Count", "Retries": "Count"}


def emf_record(namespace: str, dimensions: dict, metrics: dict, properties: dict | None = None) -> dict:
    return {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [{
                "Namespace": namespace,
                "Dimensions": [sorted(dimensions)],
                "Metrics": [{"Name": k, "Unit": _UNITS.get(k, "None")} for k in metrics],
            }],
        },
        **dimensions, **metrics, **(properties or {}),
    }


def emit_metrics(namespace: str, dimensions: dict, metrics: dict, properties: dict | None = None) -> None:
    line = json.dumps(emf_record(namespace, dimensions, metrics, properties))
    if os.environ.get("AWS_LAMBDA_FUNCTION_NAME") or os.environ.get("RDS_EMF_STDOUT"):
        print(line, file=sys.stdout, flush=True)
    elif path := os.environ.get("RDS_METRICS_FILE"):
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
