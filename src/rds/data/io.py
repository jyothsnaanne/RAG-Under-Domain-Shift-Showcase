"""Read the processed data written by rds.data.etl."""
from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_domain(processed_dir: str | Path, domain: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (documents, chunks, questions) for one domain ("squad" or "covidqa")."""
    d = Path(processed_dir) / domain
    if not d.exists():
        raise FileNotFoundError(f"{d} not found: run `python -m rds.data.etl` first")
    return read_jsonl(d / "documents.jsonl"), read_jsonl(d / "chunks.jsonl"), read_jsonl(d / "questions.jsonl")


def by_split(items: list[dict], split: str) -> list[dict]:
    return [x for x in items if x["split"] == split]
