"""U3 Extractive reader: fine-tune ONE architecture on a chosen domain (Experiments 1 and 2).

Same script, same hyper-parameters; only the training data changes:

  python -m rds.reader.train_reader --train-domain squad    # Experiment 1 (and 2a)
  python -m rds.reader.train_reader --train-domain covidqa  # Experiment 2b
  python -m rds.reader.train_reader --train-domain covidqa --init-from models/reader-squad  # 2c (bonus)

It follows the SageMaker training-job contract, so `scripts/launch_sagemaker_training.py`
runs the same file unchanged on an ml.g5 Spot instance:
  SM_CHANNEL_TRAIN -> processed data dir, SM_MODEL_DIR -> where the model is saved.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np


def build_examples(processed_dir: str, domain: str, split: str, limit: int | None, seed: int) -> list[dict]:
    from rds.data.io import by_split, load_domain

    docs, _, questions = load_domain(processed_dir, domain)
    text = {d["doc_id"]: d["text"] for d in docs}
    qs = by_split(questions, split)
    if limit:
        qs = random.Random(seed).sample(qs, min(limit, len(qs)))
    return [{"id": q["qid"], "question": q["question"], "context": text[q["doc_id"]],
             "answer_text": q["answers"][0], "answer_start": q["answer_starts"][0]} for q in qs]


def tokenize_for_training(examples: dict, tokenizer, max_length: int, stride: int) -> dict:
    """Standard sliding-window preprocessing for span extraction.

    Long contexts (COVID-QA papers are about 4,000 words) are split into overlapping windows.
    Windows that do not contain the answer are labelled with the CLS position (index 0)."""
    enc = tokenizer(
        [q.strip() for q in examples["question"]], examples["context"],
        truncation="only_second", max_length=max_length, stride=stride,
        return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
    )
    sample_map = enc.pop("overflow_to_sample_mapping")
    starts, ends = [], []
    for i, offsets in enumerate(enc["offset_mapping"]):
        ex = sample_map[i]
        a_start = examples["answer_start"][ex]
        a_end = a_start + len(examples["answer_text"][ex].rstrip())
        seq_ids = enc.sequence_ids(i)
        ctx_start = seq_ids.index(1)
        ctx_end = len(seq_ids) - 1 - seq_ids[::-1].index(1)
        if offsets[ctx_start][0] > a_start or offsets[ctx_end][1] < a_end:
            starts.append(0)
            ends.append(0)
            continue
        s = ctx_start
        while s <= ctx_end and offsets[s][0] <= a_start:
            s += 1
        e = ctx_end
        while e >= ctx_start and offsets[e][1] >= a_end:
            e -= 1
        starts.append(s - 1)
        ends.append(e + 1)
    enc.pop("offset_mapping")
    enc["start_positions"], enc["end_positions"] = starts, ends
    return enc


def downsample_negatives(ds, keep_frac: float, seed: int):
    """Most COVID-QA windows contain no answer; keep only a fraction of them for balance."""
    rng = np.random.default_rng(seed)
    keep = [i for i, s in enumerate(ds["start_positions"]) if s != 0 or rng.random() < keep_frac]
    return ds.select(keep)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-domain", choices=["squad", "covidqa"], required=True)
    p.add_argument("--processed-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data/processed"))
    p.add_argument("--output-dir", default=os.environ.get("SM_MODEL_DIR"))
    p.add_argument("--base-model", default="distilbert-base-uncased")
    p.add_argument("--init-from", default=None, help="start from an already fine-tuned reader (Experiment 2c)")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--negative-keep", type=float, default=0.1)
    p.add_argument("--limit", type=int, default=None, help="cap training questions (smoke tests)")
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    from datasets import Dataset
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        default_data_collator,
        set_seed,
    )

    set_seed(a.seed)
    out = Path(a.output_dir or f"models/reader-{a.train_domain}")
    source = a.init_from or a.base_model
    tok = AutoTokenizer.from_pretrained(source)
    model = AutoModelForQuestionAnswering.from_pretrained(source)

    raw = Dataset.from_list(build_examples(a.processed_dir, a.train_domain, "train", a.limit, a.seed))
    feats = raw.map(lambda b: tokenize_for_training(b, tok, a.max_length, a.stride),
                    batched=True, remove_columns=raw.column_names)
    feats = downsample_negatives(feats, a.negative_keep, a.seed)
    print(f"{len(raw):,} questions -> {len(feats):,} training windows")

    total_steps = a.max_steps if a.max_steps > 0 else int(-(-len(feats) // a.batch_size) * a.epochs)
    args = TrainingArguments(  # warmup given in steps: `warmup_ratio` was removed in transformers 5
        output_dir=str(out / "checkpoints"), num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr, per_device_train_batch_size=a.batch_size, weight_decay=0.01,
        warmup_steps=int(0.1 * total_steps), logging_steps=50, save_strategy="no", seed=a.seed, report_to=[],
        fp16=__import__("torch").cuda.is_available(),
    )
    Trainer(model=model, args=args, train_dataset=feats, data_collator=default_data_collator).train()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "training_config.json").write_text(json.dumps(
        {**vars(a), "output_dir": str(out), "train_questions": len(raw), "train_windows": len(feats)},
        indent=2, default=str))
    print(f"saved reader to {out}")


if __name__ == "__main__":
    main()
