"""U2 Retrieval: BM25 over the same chunks that are indexed in the Bedrock Knowledge Base."""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .base import Passage

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "how", "with", "did", "does", "do"]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.index = BM25Okapi([tokenize(c["text"]) for c in chunks], k1=k1, b=b)

    def search(self, query: str, k: int = 5) -> list[Passage]:
        scores = self.index.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [Passage(self.chunks[i]["chunk_id"], self.chunks[i]["doc_id"], self.chunks[i]["text"], float(scores[i]))
                for i in top]
