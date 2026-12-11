"""U2 Retrieval: Amazon Bedrock Knowledge Base (Titan embeddings, S3 Vectors store).

Each chunk is uploaded as its own S3 object with a `.metadata.json` sidecar, and the
Knowledge Base uses chunking strategy NONE. Vector search therefore returns exactly the
same chunk IDs as BM25, so the two retrievers are directly comparable (ADR-003).
"""
from __future__ import annotations

import json
from typing import Any

from .base import Passage


class BedrockKBRetriever:
    name = "bedrock_kb"

    def __init__(self, knowledge_base_id: str, domain: str, split: str = "test",
                 client: Any | None = None, region: str | None = None):
        if client is None:
            import boto3
            client = boto3.client("bedrock-agent-runtime", region_name=region)
        self.client, self.kb_id, self.domain, self.split = client, knowledge_base_id, domain, split

    def search(self, query: str, k: int = 5) -> list[Passage]:
        resp = self.client.retrieve(
            knowledgeBaseId=self.kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": {
                "numberOfResults": k,
                "filter": {"andAll": [
                    {"equals": {"key": "domain", "value": self.domain}},
                    {"equals": {"key": "split", "value": self.split}},
                ]},
            }},
        )
        out = []
        for r in resp.get("retrievalResults", []):
            meta = r.get("metadata", {})
            out.append(Passage(meta.get("chunk_id", ""), meta.get("doc_id", ""),
                               r["content"]["text"], float(r.get("score", 0.0))))
        return out


def chunk_to_s3_objects(chunk: dict) -> tuple[str, str, str, str]:
    """Return (text_key, text_body, metadata_key, metadata_body) for one chunk."""
    safe = chunk["chunk_id"].replace(":", "_").replace("#", "-").replace("/", "_")
    key = f"kb/{chunk['domain']}/{chunk['split']}/{safe}.txt"
    meta = {"metadataAttributes": {k: chunk[k] for k in ("chunk_id", "doc_id", "domain", "split")}}
    return key, chunk["text"], key + ".metadata.json", json.dumps(meta)
