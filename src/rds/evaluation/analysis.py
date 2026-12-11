"""U6 Analysis: bootstrap confidence intervals for score differences, and error categories.

Used by scripts/analyze_results.py (B8). numpy is imported inside the functions that need it.
"""
from __future__ import annotations

from rds.generative.prompts import is_abstention

CATEGORIES = ["retrieval_miss", "abstained", "semantically_close", "too_long", "too_short", "wrong_answer"]


def _resample_means(values, n_boot: int, seed: int):
    import numpy as np

    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    return arr[idx].mean(axis=1)


def _summarize(boot, observed: float) -> dict:
    import numpy as np

    lo, hi = np.percentile(boot, [2.5, 97.5])
    # two-sided bootstrap p-value for "the true difference is 0"
    p = 2 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return {"diff": observed, "lo": float(lo), "hi": float(hi), "p": min(p, 1.0), "significant": not (lo <= 0 <= hi)}


def mean_ci(values, n_boot: int = 10000, seed: int = 42) -> dict:
    """Mean with a 95% percentile-bootstrap interval, resampling questions."""
    boot = _resample_means(values, n_boot, seed)
    import numpy as np

    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(sum(values) / len(values)), "lo": float(lo), "hi": float(hi)}


def paired_bootstrap(a, b, n_boot: int = 10000, seed: int = 42) -> dict:
    """mean(a) - mean(b) for scores of two systems on the SAME questions (same order)."""
    if len(a) != len(b):
        raise ValueError(f"paired scores need equal length, got {len(a)} and {len(b)}")
    diffs = [x - y for x, y in zip(a, b)]
    return _summarize(_resample_means(diffs, n_boot, seed), sum(diffs) / len(diffs))


def unpaired_bootstrap(a, b, n_boot: int = 10000, seed: int = 42) -> dict:
    """mean(a) - mean(b) for scores on DIFFERENT questions (e.g. SQuAD vs COVID-QA)."""
    boot = _resample_means(a, n_boot, seed) - _resample_means(b, n_boot, seed + 1)
    return _summarize(boot, sum(a) / len(a) - sum(b) / len(b))


def categorize(row: dict, token_f1: float, bertscore: float, f1_threshold: float = 0.5,
               close_bertscore: float = 60.0) -> str | None:
    """Why a prediction is wrong (token F1 below the threshold); None if it is not wrong.

    Checked in this order, so each wrong answer gets exactly one label. `bertscore` is on the 0-100 scale."""
    if token_f1 >= f1_threshold:
        return None
    if not row["retrieval_hit"]:
        return "retrieval_miss"
    if is_abstention(row["pred"]):
        return "abstained"
    if bertscore >= close_bertscore:
        return "semantically_close"
    pred_len, gold_len = len(row["pred"].split()), len(row["golds"][0].split())
    if pred_len > 2 * max(gold_len, 1):
        return "too_long"
    if pred_len < 0.5 * gold_len:
        return "too_short"
    return "wrong_answer"
