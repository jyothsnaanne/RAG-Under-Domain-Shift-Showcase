from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Passage:
    chunk_id: str
    doc_id: str
    text: str
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[Passage]: ...


def recall_at_k(retrieved: list[Passage], gold_chunk_ids: list[str]) -> bool:
    """True if any retrieved passage is a gold chunk (contains the reference answer)."""
    gold = set(gold_chunk_ids)
    return any(p.chunk_id in gold for p in retrieved)
