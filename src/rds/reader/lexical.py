"""Lower-bound baseline that needs no training: return the retrieved sentence with the most
question-word overlap. It is a classic sliding-window style baseline; it shows how far plain
word matching gets, and lets the evaluation harness be tested end to end without a GPU."""
from __future__ import annotations

import re

from rds.reader.extractive import ReaderAnswer
from rds.retrieval.bm25 import tokenize

_SENT = re.compile(r"(?<=[.!?])\s+")


class LexicalSentenceReader:
    def answer(self, question: str, passages) -> ReaderAnswer:
        q = set(tokenize(question))
        best = ReaderAnswer("", -1.0, "")
        for rank, p in enumerate(passages):
            for s in _SENT.split(p.text):
                score = len(q & set(tokenize(s))) - 0.01 * rank
                if score > best.score:
                    best = ReaderAnswer(s.strip(), float(score), p.chunk_id)
        return best
