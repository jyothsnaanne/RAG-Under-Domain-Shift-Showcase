"""Prompt engineering for the generative system (versioned, so results record which prompt made them)."""
from __future__ import annotations

import random
import re

PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """You answer questions using ONLY the numbered passages you are given.

Rules:
1. Find the passage that contains the answer and copy the shortest phrase from it that fully answers the question.
2. Do not add facts that are not in the passages, and do not explain your reasoning.
3. If no passage contains the answer, reply exactly: I don't know
4. Reply in this format and nothing else:
<answer>the answer</answer><source>passage number</source>"""

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_SOURCE = re.compile(r"<source>\s*\[?(\d+)\]?\s*</source>", re.IGNORECASE)


def snippet_around_answer(context: str, start: int, answer: str, words: int = 40) -> str:
    """A short window of the source text around the answer, used in few-shot examples."""
    left = context[:start].split()[-words:]
    right = context[start + len(answer):].split()[:words]
    return " ".join(left + [answer.strip()] + right)


def select_examples(train_questions: list[dict], documents: dict[str, str], n: int = 3, seed: int = 42) -> list[dict]:
    """Pick n labelled examples from the TRAINING split of the example domain (never the test split)."""
    pool = [q for q in train_questions if q["split"] == "train"]
    out = []
    for q in random.Random(seed).sample(pool, n):
        ctx = snippet_around_answer(documents[q["doc_id"]], q["answer_starts"][0], q["answers"][0])
        out.append({"passage": ctx, "question": q["question"], "answer": q["answers"][0].strip()})
    return out


def format_passages(passages) -> str:
    return "\n\n".join(f"[{i}] {p.text}" for i, p in enumerate(passages, 1))


def build_messages(question: str, passages, examples: list[dict]) -> list[dict]:
    """Bedrock Converse messages: few-shot turns, then the real question."""
    msgs = []
    for ex in examples:
        msgs.append({"role": "user", "content": [{"text": f"Passages:\n[1] {ex['passage']}\n\nQuestion: {ex['question']}"}]})
        msgs.append({"role": "assistant", "content": [{"text": f"<answer>{ex['answer']}</answer><source>1</source>"}]})
    msgs.append({"role": "user", "content": [{"text": f"Passages:\n{format_passages(passages)}\n\nQuestion: {question}"}]})
    return msgs


def parse_answer(text: str) -> tuple[str, int | None]:
    """Return (answer, 1-based source index or None). Falls back to the raw text if tags are missing."""
    m = _ANSWER.search(text)
    answer = (m.group(1) if m else text).strip()
    s = _SOURCE.search(text)
    return answer, int(s.group(1)) if s else None


def is_abstention(answer: str) -> bool:
    return answer.strip().lower().rstrip(".") in {"i don't know", "i do not know", "unknown"}
