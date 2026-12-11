"""Fill results/bertscore_cache.json with per-question BERTScore F1 for the runs the final notebook uses.

  python scripts/cache_bertscores.py        # about 2 minutes on a GPU; already cached runs are skipped

The notebook (notebooks/final_project.ipynb) reads this cache, so it runs end to end without the scoring model.
"""
from __future__ import annotations

import time

from rds.evaluation.assignment import bertscores, load_predictions

RETRIEVERS = {"bm25": "results/bm25/predictions", "bedrock_kb": "results/kb/predictions"}
# (experiment, system, trained / prompted on, tested on): in-domain pairs first, then the cross-domain extra
RUNS = [("exp1", "extractive", "squad", "squad"), ("exp1", "rag", "squad", "squad"),
        ("exp2", "extractive", "covidqa", "covidqa"), ("exp2", "rag", "covidqa", "covidqa"),
        ("exp1", "extractive", "squad", "covidqa"), ("exp1", "rag", "squad", "covidqa"),
        ("exp2", "extractive", "squad+covidqa", "covidqa")]


def main() -> None:
    for retr, pred_dir in RETRIEVERS.items():
        for exp, system, train, test in RUNS:
            run_id = f"{exp}__{system}__train-{train}__test-{test}__{retr}"
            t0 = time.time()
            rows = load_predictions(pred_dir, run_id)
            scores = bertscores(rows, run_id)
            print(f"{run_id}: n={len(rows)} mean BERTScore {sum(scores) / len(scores):.1f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
