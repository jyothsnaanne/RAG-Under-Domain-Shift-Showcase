"""Write the few-shot examples used by the demo API to infra/few_shot.json.

The experiments (scripts/run_experiments.py) give the generative system 3 examples chosen by
`select_examples` from the SQuAD TRAIN split with seed 42. The deployed API must use the same ones,
otherwise the demo is a different system from the one that was evaluated.

  python scripts/make_demo_examples.py            # then redeploy the stack (the file becomes FEW_SHOT_EXAMPLES)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rds.data.io import load_domain
from rds.generative.prompts import PROMPT_VERSION, select_examples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--out", default="infra/few_shot.json")
    a = p.parse_args()

    docs, _, questions = load_domain(a.processed_dir, "squad")
    examples = select_examples(questions, {d["doc_id"]: d["text"] for d in docs})
    text = json.dumps(examples, separators=(",", ":"))
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"wrote {len(examples)} examples ({len(text)} bytes, prompt {PROMPT_VERSION}) to {a.out}")


if __name__ == "__main__":
    main()
