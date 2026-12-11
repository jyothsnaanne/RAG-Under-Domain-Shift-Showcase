"""Deployment-specific values live in infra/deploy.local.json, which is git-ignored and never published.

Copy infra/deploy.local.example.json to infra/deploy.local.json and fill it in. A value given on the command line
(`cdk deploy -c region=...`) wins over the file; a blank value in the file means "not set".
"""
from __future__ import annotations

import json
from pathlib import Path

KEYS = ("region", "budgetEmail", "budgetUsd", "modelId", "agentRuntimeArn")


def load_local_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    unknown = sorted(set(data) - set(KEYS))
    if unknown:
        raise ValueError(f"unknown keys in {p.name}: {unknown} (allowed: {list(KEYS)})")
    return {k: v for k, v in data.items() if v not in ("", None)}
