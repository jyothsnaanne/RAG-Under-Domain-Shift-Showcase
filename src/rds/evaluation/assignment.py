"""Analysis in the format the CMSC 516 assignment asks for (see CLAUDE.md, "The assignment").

Two systems, each built and tested in each domain: the non-generative one (BM25 + fine-tuned reader) and the
generative one (same retrieval + an LLM given examples from the tested domain). Every test question is scored with
BERTScore F1 and sorted into one of four groups using a cutoff:

  both right / only non-generative right / only generative right / both wrong

Wrong answers are also labelled with the kind of error, including whether retrieval missed the passage or the system
had the passage and still got it wrong ("misread"), and cases where BERTScore gives a wrong answer a high score
are listed. numpy and the BERTScore model are only loaded when needed.
"""
from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from pathlib import Path

from rds.evaluation.analysis import _resample_means
from rds.evaluation.metrics import token_f1
from rds.generative.prompts import is_abstention

GROUPS = ["both right", "only non-generative right", "only generative right", "both wrong"]
ERROR_KINDS = ["retrieval missed", "abstained", "too short", "too long", "other wrong"]


def load_predictions(pred_dir: str | Path, run_id: str) -> list[dict]:
    path = Path(pred_dir) / f"{run_id}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bertscores(rows: list[dict], run_id: str, cache_path: str | Path = "results/bertscore_cache.json",
               compute: Callable[[list[str], list[list[str]]], list[float]] | None = None) -> list[float]:
    """Per-question BERTScore F1 (0-100, rescaled with the standard baseline), cached in a JSON file.

    The cache makes the analysis run in seconds without the roberta-large model; a missing entry is computed
    (GPU or CPU, about a minute) and saved."""
    cache_file = Path(cache_path)
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    qids = [r["qid"] for r in rows]
    hit = cache.get(run_id)
    if hit and hit["qids"] == qids:
        return hit["bert"]
    if compute is None:
        from rds.evaluation.metrics import bertscore_f1
        compute = bertscore_f1
    scores = [round(100 * float(s), 3) for s in compute([r["pred"] for r in rows], [r["golds"] for r in rows])]
    cache[run_id] = {"qids": qids, "bert": scores}
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache), encoding="utf-8")
    return scores


def sort_into_groups(non_generative: list[float], generative: list[float], cutoff: float) -> list[str]:
    """One group label per question. A system is 'right' when its BERTScore is at least the cutoff."""
    if len(non_generative) != len(generative):
        raise ValueError("both systems must be scored on the same questions")
    labels = []
    for a, b in zip(non_generative, generative):
        ok_a, ok_b = a >= cutoff, b >= cutoff
        labels.append(GROUPS[0] if ok_a and ok_b else GROUPS[1] if ok_a else GROUPS[2] if ok_b else GROUPS[3])
    return labels


def error_kind(row: dict, bertscore: float, cutoff: float) -> str | None:
    """None if the answer is right; otherwise why it is wrong. Checked in this order, one label each."""
    if bertscore >= cutoff:
        return None
    if not row["retrieval_hit"]:
        return "retrieval missed"
    if is_abstention(row["pred"]):
        return "abstained"
    pred_len, gold_len = len(row["pred"].split()), len(row["golds"][0].split())
    if pred_len > 2 * max(gold_len, 1):
        return "too long"
    if pred_len < 0.5 * gold_len:
        return "too short"
    return "other wrong"


def pick_examples(rows_a: list[dict], rows_b: list[dict], scores_a: list[float], scores_b: list[float],
                  labels: list[str], per_group: int = 3, seed: int = 42) -> dict[str, list[dict]]:
    """Reproducible random examples per group (all of them if a group has fewer). a = non-generative, b = generative."""
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {}
    for group in GROUPS:
        idx = [i for i, g in enumerate(labels) if g == group]
        out[group] = [{
            "question": rows_a[i]["question"], "reference": rows_a[i]["golds"][0].strip(),
            "non_generative": rows_a[i]["pred"], "generative": rows_b[i]["pred"],
            "bertscore_non_generative": round(scores_a[i]), "bertscore_generative": round(scores_b[i]),
            "retrieval_found_passage": bool(rows_b[i]["retrieval_hit"]),
        } for i in sorted(rng.sample(idx, min(per_group, len(idx))))]
    return out


def numbers_in(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def high_but_wrong(rows: list[dict], scores: list[float], cutoff: float, max_token_f1: float = 0.5) -> list[dict]:
    """Answers BERTScore calls right (at or above the cutoff) although they share few words with the reference.

    These are the 'wrong answer that looks like the right one' cases (a wrong number, name or year, like "20 mg" for
    "10 mg"). `numbers_differ` marks the clear-cut ones: both texts contain numbers and the numbers are not the same.
    The rest still need reading by a person, because some are correct but shorter or reworded answers."""
    out = []
    for r, s in zip(rows, scores):
        f1 = token_f1(r["pred"], r["golds"])
        if s >= cutoff and f1 <= max_token_f1:
            a, b = numbers_in(r["pred"]), numbers_in(r["golds"][0])
            out.append({"question": r["question"], "reference": r["golds"][0].strip(), "answer": r["pred"],
                        "bertscore": round(s), "token_f1": round(f1, 2), "numbers_differ": bool(a and b and a != b)})
    return out


def drop_difference(a_nongen: list[float], b_nongen: list[float], a_gen: list[float], b_gen: list[float],
                    n_boot: int = 10000, seed: int = 42) -> dict:
    """How much more the non-generative system loses from domain A to domain B than the generative one does.

    difference = (A - B for non-generative) - (A - B for generative), with a 95% bootstrap interval that resamples
    the questions of each of the four test sets independently (they are different questions)."""
    import numpy as np

    def mean(x):
        return sum(x) / len(x)

    ng = _resample_means(a_nongen, n_boot, seed) - _resample_means(b_nongen, n_boot, seed + 1)
    g = _resample_means(a_gen, n_boot, seed + 2) - _resample_means(b_gen, n_boot, seed + 3)
    boot = ng - g
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"non_generative_drop": mean(a_nongen) - mean(b_nongen), "generative_drop": mean(a_gen) - mean(b_gen),
            "difference": (mean(a_nongen) - mean(b_nongen)) - (mean(a_gen) - mean(b_gen)),
            "lo": float(lo), "hi": float(hi), "significant": not (lo <= 0 <= hi)}
