"""B9: export the CloudWatch metrics the demo produced (dashboard data) to docs/demo as JSON and a chart.

  python scripts/export_demo_metrics.py --hours 3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import boto3

SYSTEMS = {"bedrock_rag": "RAG (Lambda)", "agentic_rag": "Agent (AgentCore)"}
METRICS = ["LatencyMs", "InputTokens", "OutputTokens", "CostUSD", "ToolCalls", "Retries"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--hours", type=int, default=3)
    p.add_argument("--out-dir", default="docs/demo")
    a = p.parse_args()

    cw = boto3.client("cloudwatch", region_name=a.region)
    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(hours=a.hours)
    listed = cw.list_metrics(Namespace="RagDomainShift")["Metrics"]
    data: dict = {}
    for system in SYSTEMS:
        data[system] = {}
        for name in METRICS:
            for m in (x for x in listed if x["MetricName"] == name and {"Name": "System", "Value": system} in x["Dimensions"]):
                st = cw.get_metric_statistics(Namespace="RagDomainShift", MetricName=name, Dimensions=m["Dimensions"],
                                              StartTime=start, EndTime=end, Period=a.hours * 3600,
                                              Statistics=["Sum", "Average", "SampleCount"])["Datapoints"]
                if st:
                    n = sum(p["SampleCount"] for p in st)
                    data[system][name] = {"calls": int(n), "sum": sum(p["Sum"] for p in st),
                                          "average": sum(p["Sum"] for p in st) / n}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cloudwatch_metrics.json").write_text(json.dumps({"window_hours": a.hours, "namespace": "RagDomainShift",
                                                            "metrics": data}, indent=2), encoding="utf-8")
    for system, ms in data.items():
        print(system, {k: (v["calls"], round(v["average"], 5)) for k, v in ms.items()} or "NO DATA")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: chart skipped")
        return
    have = [s for s in SYSTEMS if data[s].get("LatencyMs")]
    if not have:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (name, title, scale) in zip(axes, [("LatencyMs", "Average latency (s)", 1000), ("CostUSD", "Average cost per question (USD)", 1),
                                              ("InputTokens", "Average input tokens", 1)]):
        vals = [data[s][name]["average"] / scale if name in data[s] else 0 for s in have]
        ax.bar([SYSTEMS[s] for s in have], vals, color=["#4C78A8", "#F58518"][: len(have)])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Demo API: CloudWatch metrics from the B9 check", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "cloudwatch_metrics.png", dpi=150)
    print("chart saved")


if __name__ == "__main__":
    main()
