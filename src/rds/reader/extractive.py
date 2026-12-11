"""U3 Extractive reader inference: pick the best answer span across the retrieved passages."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from rds.retrieval.base import Passage


@dataclass
class ReaderAnswer:
    text: str
    score: float
    chunk_id: str


class LocalReader:
    """Runs a fine-tuned Hugging Face model in-process (laptop, Colab, SageMaker batch).

    Span decoding is done here rather than with `pipeline("question-answering")`, which was
    removed in transformers 5. Score = start logit + end logit of the best valid span."""

    def __init__(self, model_dir: str, device: int | None = None, max_answer_tokens: int = 64,
                 max_length: int = 384, stride: int = 128):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if (device is None and torch.cuda.is_available()) or device == 0 else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_dir).to(self.device).eval()
        self.max_answer_tokens, self.max_length, self.stride = max_answer_tokens, max_length, stride

    def _best_span(self, question: str, context: str) -> tuple[str, float]:
        enc = self.tok(question, context, truncation="only_second", max_length=self.max_length, stride=self.stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True, padding=True,
                       return_tensors="pt")
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        with self.torch.no_grad():
            out = self.model(**{k: v.to(self.device) for k, v in enc.items()})
        best_text, best_score = "", float("-inf")
        for w in range(len(offsets)):
            ctx = [i for i, s in enumerate(enc.sequence_ids(w)) if s == 1]
            if not ctx:
                continue
            lo, hi = ctx[0], ctx[-1]
            start = out.start_logits[w, lo:hi + 1]
            end = out.end_logits[w, lo:hi + 1]
            # score every (i, j) with i <= j < i + max_answer_tokens and take the max
            scores = start[:, None] + end[None, :]
            n = scores.shape[0]
            idx = self.torch.arange(n)
            valid = (idx[None, :] >= idx[:, None]) & (idx[None, :] - idx[:, None] < self.max_answer_tokens)
            scores = scores.masked_fill(~valid.to(scores.device), float("-inf"))
            flat = int(self.torch.argmax(scores))
            i, j = divmod(flat, n)
            s = float(scores[i, j])
            if s > best_score:
                a, b = int(offsets[w][lo + i][0]), int(offsets[w][lo + j][1])
                best_text, best_score = context[a:b], s
        return best_text.strip(), best_score

    def answer(self, question: str, passages: list[Passage]) -> ReaderAnswer:
        best = ReaderAnswer("", float("-inf"), "")
        for p in passages:
            text, score = self._best_span(question, p.text)
            if score > best.score:
                best = ReaderAnswer(text, score, p.chunk_id)
        return best


class SageMakerReader:
    """Calls the reader hosted on a SageMaker serverless endpoint (used by the demo API)."""

    def __init__(self, endpoint_name: str, client: Any | None = None, region: str | None = None):
        if client is None:
            import boto3
            client = boto3.client("sagemaker-runtime", region_name=region)
        self.client, self.endpoint = client, endpoint_name

    def answer(self, question: str, passages: list[Passage]) -> ReaderAnswer:
        best = ReaderAnswer("", float("-inf"), "")
        for p in passages:
            resp = self.client.invoke_endpoint(
                EndpointName=self.endpoint, ContentType="application/json",
                Body=json.dumps({"inputs": {"question": question, "context": p.text}}))
            r = json.loads(resp["Body"].read())
            r = r[0] if isinstance(r, list) else r
            if r["score"] > best.score:
                best = ReaderAnswer(r["answer"].strip(), float(r["score"]), p.chunk_id)
        return best
