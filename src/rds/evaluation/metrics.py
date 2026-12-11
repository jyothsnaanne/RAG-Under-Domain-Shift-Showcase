"""U6 Metrics: SQuAD exact match / token F1 (official normalisation) and BERTScore F1."""
from __future__ import annotations

import re
import string
from collections import Counter
from functools import lru_cache

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalize(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def exact_match(pred: str, golds: list[str]) -> float:
    return float(max(normalize(pred) == normalize(g) for g in golds))


def _f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g:
        return float(p == g)
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred: str, golds: list[str]) -> float:
    return max(_f1(pred, g) for g in golds)


def bertscore_f1(preds: list[str], golds: list[list[str]], model_type: str = "roberta-large",
                 batch_size: int = 32) -> list[float]:
    """BERTScore F1 against the best-matching reference, rescaled with the standard baseline (ADR-005).

    Requires `pip install bert-score` (downloads roberta-large on first use, about 1.4 GB)."""
    scorer = _scorer(model_type, batch_size)
    _, _, f1 = scorer.score([p if p.strip() else "-" for p in preds], golds)
    return [float(x) for x in f1]


@lru_cache(maxsize=2)
def _scorer(model_type: str, batch_size: int):
    """Load the model once per process (about 1.4 GB), not once per scored run."""
    from bert_score import BERTScorer

    return BERTScorer(model_type=model_type, lang="en", rescale_with_baseline=True, batch_size=batch_size)
