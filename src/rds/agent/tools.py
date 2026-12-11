"""U5 Agent tools. Pure Python so they can be unit-tested without Bedrock.

`QAToolbox` holds the retrievers and an optional extractive reader; `build_strands_tools`
wraps its methods as Strands `@tool` functions for the agent to call.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rds.retrieval.base import Passage
from rds.retrieval.bm25 import tokenize

COLLECTIONS = {
    "wikipedia": "General encyclopedic articles: history, places, people, science, sport, culture (SQuAD).",
    "medical": "COVID-19 and virology research papers: transmission, symptoms, treatments, proteins (COVID-QA).",
}


def grounding_score(answer: str, passage_text: str) -> float:
    """Share of the answer's content words that appear in the passage (0-1).

    A cheap, deterministic faithfulness check: an extractive or properly grounded answer
    scores about 1.0, and a hallucinated one scores low."""
    words = tokenize(answer)
    if not words:
        return 0.0
    vocab = set(tokenize(passage_text))
    return sum(w in vocab for w in words) / len(words)


@dataclass
class QAToolbox:
    retrievers: dict          # collection name -> Retriever
    reader: object | None = None
    k: int = 5
    seen: dict = field(default_factory=dict)     # chunk_id -> Passage, everything retrieved so far
    trace: list = field(default_factory=list)    # tool-call log for evaluation and debugging

    def list_collections(self) -> str:
        self.trace.append({"tool": "list_collections"})
        return "\n".join(f"- {name}: {desc}" for name, desc in COLLECTIONS.items() if name in self.retrievers)

    def search(self, query: str, collection: str) -> str:
        if collection not in self.retrievers:
            return f"Unknown collection '{collection}'. Use one of: {', '.join(self.retrievers)}"
        passages: list[Passage] = self.retrievers[collection].search(query, k=self.k)
        for p in passages:
            self.seen[p.chunk_id] = p
        self.trace.append({"tool": "search", "query": query, "collection": collection,
                           "chunk_ids": [p.chunk_id for p in passages]})
        return "\n\n".join(f"[{p.chunk_id}] {p.text}" for p in passages) or "No passages found."

    def extract(self, question: str, chunk_ids: list[str]) -> str:
        if self.reader is None:
            return "Extractive reader is not available; answer from the passages yourself."
        passages = [self.seen[c] for c in chunk_ids if c in self.seen]
        if not passages:
            return "None of those chunk ids have been retrieved yet. Call search first."
        r = self.reader.answer(question, passages)
        self.trace.append({"tool": "extract", "chunk_ids": chunk_ids, "answer": r.text, "score": r.score})
        return f"answer: {r.text}\nsource: {r.chunk_id}\nconfidence: {r.score:.2f}"

    def check(self, answer: str, chunk_id: str) -> str:
        p = self.seen.get(chunk_id)
        if p is None:
            return f"FAIL: chunk {chunk_id} was never retrieved."
        s = grounding_score(answer, p.text)
        verdict = "PASS" if s >= 0.8 else "FAIL"
        self.trace.append({"tool": "check", "chunk_id": chunk_id, "score": round(s, 3), "verdict": verdict})
        return f"{verdict}: {s:.0%} of the answer's content words appear in {chunk_id}."


def build_strands_tools(box: QAToolbox) -> list:
    from strands import tool

    @tool
    def list_collections() -> str:
        """List the document collections that can be searched, with what each contains."""
        return box.list_collections()

    @tool
    def search_documents(query: str, collection: str) -> str:
        """Search one collection and return the top passages, each prefixed with its [chunk_id].

        Args:
            query: Search query. Rephrase with synonyms or key terms if a first search fails.
            collection: Name of the collection, e.g. "wikipedia" or "medical".
        """
        return box.search(query, collection)

    @tool
    def extract_answer_span(question: str, chunk_ids: list[str]) -> str:
        """Run the fine-tuned extractive reader on retrieved passages; returns the best exact span.

        Args:
            question: The user's question.
            chunk_ids: Chunk ids from a previous search_documents call.
        """
        return box.extract(question, chunk_ids)

    @tool
    def check_grounding(answer: str, chunk_id: str) -> str:
        """Check that an answer is supported by the passage it cites. Always call before answering.

        Args:
            answer: The answer you intend to give.
            chunk_id: The chunk id of the passage that supports it.
        """
        return box.check(answer, chunk_id)

    return [list_collections, search_documents, extract_answer_span, check_grounding]


_ID = re.compile(r"\[?([a-z]+:[^\]\s#]+#\d+)\]?")


def find_chunk_id(text: str) -> str | None:
    m = _ID.search(text or "")
    return m.group(1) if m else None
