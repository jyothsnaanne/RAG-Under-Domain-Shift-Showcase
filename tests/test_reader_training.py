"""Smoke test for U3: preprocessing labels the right tokens, and a training step runs end to end.
Uses a tiny randomly-initialised model and a word-level tokenizer built in the test (no downloads)."""
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from rds.reader.train_reader import tokenize_for_training

TEXT = "The receptor ACE2 mediates entry of the virus into host cells . Fever is common ."


@pytest.fixture()
def tiny_model_dir(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import DistilBertConfig, DistilBertForQuestionAnswering, PreTrainedTokenizerFast

    words = sorted(set((TEXT + " which mediates entry what is common").lower().split()))
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + words)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]")
    tok.backend_tokenizer.normalizer = __import__("tokenizers").normalizers.Lowercase()
    cfg = DistilBertConfig(vocab_size=len(vocab), dim=32, n_layers=1, n_heads=2, hidden_dim=64,
                           max_position_embeddings=64)
    DistilBertForQuestionAnswering(cfg).save_pretrained(tmp_path / "base")
    tok.save_pretrained(tmp_path / "base")
    return tok, tmp_path


def test_answer_span_labels(tiny_model_dir):
    tok, _ = tiny_model_dir
    start = TEXT.index("ACE2")
    enc = tokenize_for_training({"question": ["Which receptor mediates entry ?"], "context": [TEXT],
                                 "answer_start": [start], "answer_text": ["ACE2"]}, tok, max_length=32, stride=8)
    s, e = enc["start_positions"][0], enc["end_positions"][0]
    assert tok.decode(enc["input_ids"][0][s:e + 1]) == "ace2"


def test_window_without_answer_points_to_cls(tiny_model_dir):
    tok, _ = tiny_model_dir
    start = TEXT.index("Fever")
    enc = tokenize_for_training({"question": ["What is common ?"], "context": [TEXT],
                                 "answer_start": [start], "answer_text": ["Fever"]}, tok, max_length=16, stride=4)
    labels = list(zip(enc["start_positions"], enc["end_positions"]))
    assert (0, 0) in labels and any(s > 0 for s, _ in labels)


def test_training_runs_and_saves(tiny_model_dir, tmp_path, monkeypatch):
    _, d = tiny_model_dir
    proc = tmp_path / "processed" / "covidqa"
    proc.mkdir(parents=True)
    (proc / "documents.jsonl").write_text(json.dumps({"doc_id": "covidqa:1", "split": "train", "text": TEXT}) + "\n")
    (proc / "chunks.jsonl").write_text("")
    q = {"qid": "covidqa:1", "split": "train", "doc_id": "covidqa:1", "question": "Which receptor mediates entry ?",
         "answers": ["ACE2"], "answer_starts": [TEXT.index("ACE2")], "qtype": "which", "gold_chunk_ids": []}
    (proc / "questions.jsonl").write_text(json.dumps(q) + "\n")
    out = tmp_path / "reader"
    monkeypatch.setattr("sys.argv", ["x", "--train-domain", "covidqa", "--processed-dir", str(tmp_path / "processed"),
                                     "--base-model", str(d / "base"), "--output-dir", str(out), "--max-steps", "2",
                                     "--batch-size", "2", "--max-length", "32", "--stride", "8"])
    from rds.reader.train_reader import main
    main()
    assert (out / "config.json").exists()
    assert json.loads((out / "training_config.json").read_text())["train_domain"] == "covidqa"


def test_local_reader_inference(tiny_model_dir):
    from rds.reader.extractive import LocalReader
    from rds.retrieval.base import Passage

    _tok, d = tiny_model_dir
    r = LocalReader(str(d / "base"), device=-1).answer("Which receptor mediates entry ?",
                                                        [Passage("c#0", "d", TEXT, 1.0), Passage("c#1", "d", "Fever is common .", 1.0)])
    assert r.chunk_id in {"c#0", "c#1"} and isinstance(r.text, str)
