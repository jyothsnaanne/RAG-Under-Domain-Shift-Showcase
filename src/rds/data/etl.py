"""U1 ETL: SQuAD v1.1 + COVID-QA -> one schema (documents, chunks, questions as JSONL).

  python -m rds.data.etl                 # download the raw files if missing, then build data/processed
  python -m rds.data.etl --no-download   # build from data/raw only

Rules (aidlc-docs/construction/u1-data-pipeline/unit-design.md):
- SQuAD: one document per paragraph. Training split = the SQuAD train set. Test split = a stratified
  500-question sample of the dev set (largest-remainder allocation by question type, seed 42); the other
  dev questions are kept with split "dev". Every dev paragraph is in the test collection.
- COVID-QA: one document per article, split by article 80/20 (seed 42) with no article in both splits.
- Chunks: 200 words with a 50-word overlap and exact character offsets. A chunk is gold for a question if it
  contains a full answer span.
Stdlib only, so the same module runs in the AWS Glue Python-shell job. Output is deterministic.

Note: this module was reconstructed on 2026-12-06 after the original was lost (the old `data/` ignore rule
kept it out of git). The rebuilt splits were checked against the saved results: the COVID-QA split gives
539 test questions and 778 test chunks, and the SQuAD sample gives the same 500 questions in the same order
as results/bertscore_cache.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

SOURCES = {
    "train-v1.1.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
    "dev-v1.1.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
    "COVID-QA.json": "https://raw.githubusercontent.com/deepset-ai/COVID-QA/master/data/question-answering/COVID-QA.json",
}
SEED = 42
SQUAD_TEST_SIZE = 500
COVIDQA_TEST_FRACTION = 0.2
WH_WORDS = ("what", "which", "who", "whose", "whom", "when", "where", "why", "how")


@dataclass
class Document:
    doc_id: str
    domain: str
    split: str
    title: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    domain: str
    split: str
    start: int
    end: int
    text: str


@dataclass
class Question:
    qid: str
    domain: str
    split: str
    doc_id: str
    question: str
    answers: list[str]
    answer_starts: list[int]
    qtype: str
    gold_chunk_ids: list[str] = field(default_factory=list)


def question_type(question: str) -> str:
    """First wh-word in the question ("whom" and "whose" count as "who"), else "other"."""
    for w in re.findall(r"[a-z]+", question.lower()):
        if w in WH_WORDS:
            return "who" if w in ("whom", "whose") else w
    return "other"


def chunk_document(doc: Document, max_words: int = 200, overlap_words: int = 50) -> list[Chunk]:
    """Chunks of max_words words, a new one every max_words - overlap_words words; the last stops at the end."""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", doc.text)]
    if not words:
        return []
    step = max_words - overlap_words
    chunks, k, s = [], 0, 0
    while True:
        part = words[s:s + max_words]
        start, end = part[0][0], part[-1][1]
        chunks.append(Chunk(f"{doc.doc_id}#{k}", doc.doc_id, doc.domain, doc.split, start, end, doc.text[start:end]))
        if s + max_words >= len(words):
            return chunks
        k, s = k + 1, s + step


def link_gold_chunks(questions: list[Question], chunks_by_doc: dict[str, list[Chunk]]) -> None:
    """Set gold_chunk_ids: chunks that fully contain one of the question's answer spans (character offsets)."""
    for q in questions:
        spans = [(s, s + len(a)) for a, s in zip(q.answers, q.answer_starts)]
        q.gold_chunk_ids = [c.chunk_id for c in chunks_by_doc.get(q.doc_id, [])
                            if any(c.start <= s and e <= c.end for s, e in spans)]


def stratified_sample(questions: list[Question], n: int, seed: int = SEED) -> list[Question]:
    """n questions keeping the mix of question types (largest-remainder allocation), then shuffled."""
    groups: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        groups[q.qtype].append(q)
    total = len(questions)
    exact = {t: n * len(g) / total for t, g in groups.items()}
    alloc = {t: math.floor(e) for t, e in exact.items()}
    for t in sorted(exact, key=lambda t: exact[t] - alloc[t], reverse=True)[:n - sum(alloc.values())]:
        alloc[t] += 1
    rng = random.Random(seed)
    out: list[Question] = []
    for t in sorted(groups):
        out += rng.sample(groups[t], alloc[t])
    rng.shuffle(out)
    return out


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["data"]


def _squad_questions(p: dict, doc: Document, split: str) -> list[Question]:
    return [Question(f"squad:{qa['id']}", "squad", split, doc.doc_id, qa["question"],
                     [a["text"] for a in qa["answers"]], [a["answer_start"] for a in qa["answers"]],
                     question_type(qa["question"])) for qa in p["qas"]]


def build_squad(raw_dir: Path) -> tuple[list[Document], list[Question]]:
    docs, questions, dev_questions = [], [], []
    for fname, split in (("train-v1.1.json", "train"), ("dev-v1.1.json", "test")):
        for article in _load(raw_dir / fname):
            for i, p in enumerate(article["paragraphs"]):
                doc = Document(f"squad:{article['title']}_{i}", "squad", split, article["title"], p["context"])
                docs.append(doc)
                (questions if split == "train" else dev_questions).extend(
                    _squad_questions(p, doc, "train" if split == "train" else "dev"))
    test = stratified_sample(dev_questions, SQUAD_TEST_SIZE)
    for q in test:
        q.split = "test"
    test_ids = {q.qid for q in test}
    return docs, questions + test + [q for q in dev_questions if q.qid not in test_ids]


def build_covidqa(raw_dir: Path) -> tuple[list[Document], list[Question]]:
    articles = {}
    for a in _load(raw_dir / "COVID-QA.json"):
        p = a["paragraphs"][0]
        articles[f"covidqa:{p['document_id']}"] = p
    ids = sorted(articles)
    rng = random.Random(SEED)
    rng.shuffle(ids)
    n_test = int(COVIDQA_TEST_FRACTION * len(ids))
    test_ids = set(ids[:n_test])
    docs, questions = [], []
    for doc_id, p in articles.items():
        split = "test" if doc_id in test_ids else "train"
        docs.append(Document(doc_id, "covidqa", split, "", p["context"]))
        for qa in p["qas"]:
            questions.append(Question(f"covidqa:{qa['id']}", "covidqa", split, doc_id, qa["question"],
                                      [a["text"] for a in qa["answers"]], [a["answer_start"] for a in qa["answers"]],
                                      question_type(qa["question"])))
    train_docs = {d.doc_id for d in docs if d.split == "train"}
    assert not train_docs & test_ids, "an article is in both splits"
    return docs, questions


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in rows)


def build(raw_dir: str | Path, out_dir: str | Path) -> dict:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    report = {}
    for domain, builder in (("squad", build_squad), ("covidqa", build_covidqa)):
        docs, questions = builder(raw_dir)
        chunks_by_doc = {d.doc_id: chunk_document(d) for d in docs}
        link_gold_chunks(questions, chunks_by_doc)
        chunks = [c for d in docs for c in chunks_by_doc[d.doc_id]]
        d = out_dir / domain
        d.mkdir(parents=True, exist_ok=True)
        _write_jsonl(d / "documents.jsonl", docs)
        _write_jsonl(d / "chunks.jsonl", chunks)
        _write_jsonl(d / "questions.jsonl", questions)
        report[domain] = {
            "documents": dict(sorted(Counter(x.split for x in docs).items())),
            "chunks": dict(sorted(Counter(x.split for x in chunks).items())),
            "questions": dict(sorted(Counter(x.split for x in questions).items())),
            "test_questions_without_gold_chunk": sum(1 for q in questions if q.split == "test" and not q.gold_chunk_ids),
        }
    (out_dir / "etl_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def download(raw_dir: str | Path) -> None:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (raw_dir / name).exists():
            print(f"downloading {url}", flush=True)
            urllib.request.urlretrieve(url, raw_dir / name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--no-download", action="store_true")
    a = p.parse_args()
    if not a.no_download:
        download(a.raw_dir)
    print(json.dumps(build(a.raw_dir, a.out_dir), indent=2))


if __name__ == "__main__":
    main()
