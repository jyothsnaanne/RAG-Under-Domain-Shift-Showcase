"""Assignment-format analysis (offline): four groups, error kinds, BERTScore pitfall list, cache, drop difference."""
import json

import pytest

pytest.importorskip("numpy")

from rds.evaluation.assignment import (
    GROUPS,
    bertscores,
    drop_difference,
    error_kind,
    high_but_wrong,
    pick_examples,
    sort_into_groups,
)


def row(pred, gold="10 mg", hit=True, qid="q"):
    return {"qid": qid, "question": f"Dose {qid}?", "pred": pred, "golds": [gold], "retrieval_hit": hit}


def test_every_question_lands_in_exactly_one_of_the_four_groups():
    labels = sort_into_groups([90, 90, 10, 10, 60], [90, 10, 90, 10, 59.9], cutoff=60)
    assert labels == [GROUPS[0], GROUPS[1], GROUPS[2], GROUPS[3], GROUPS[1]]  # exactly at the cutoff counts as right
    with pytest.raises(ValueError):
        sort_into_groups([1, 2], [1], 50)


def test_error_kind_order_and_right_answers():
    assert error_kind(row("10 mg"), 95, 60) is None
    assert error_kind(row("x", hit=False), 5, 60) == "retrieval missed"          # retrieval first, even if abstained
    assert error_kind(row("I don't know", hit=False), 0, 60) == "retrieval missed"
    assert error_kind(row("I don't know"), 0, 60) == "abstained"
    assert error_kind(row(" ".join(["w"] * 30)), 10, 60) == "too long"
    assert error_kind(row("a", gold="a b c d e f g h"), 10, 60) == "too short"
    assert error_kind(row("20 mg"), 40, 60) == "other wrong"


def test_high_but_wrong_finds_the_wrong_number_that_bertscore_likes():
    rows = [row("20 mg", qid="1"), row("10 mg", qid="2"), row("a different drug entirely", qid="3"),
            row("the usual dose", gold="a daily dose of 10 mg", qid="4")]
    found = high_but_wrong(rows, [86.0, 99.0, 12.0, 70.0], cutoff=60)
    assert [f["answer"] for f in found] == ["20 mg", "the usual dose"] and found[0]["bertscore"] == 86
    assert found[0]["numbers_differ"] is True      # the assignment's own example: 20 mg for 10 mg
    assert found[1]["numbers_differ"] is False     # a vaguer answer, needs a human to judge


def test_pick_examples_is_reproducible_and_returns_all_of_a_small_group():
    rows = [row(f"p{i}", qid=str(i)) for i in range(10)]
    labels = [GROUPS[0]] * 8 + [GROUPS[3]] * 2
    a = pick_examples(rows, rows, [90.0] * 10, [90.0] * 10, labels, per_group=3)
    assert a == pick_examples(rows, rows, [90.0] * 10, [90.0] * 10, labels, per_group=3)
    assert len(a[GROUPS[0]]) == 3 and len(a[GROUPS[3]]) == 2 and a[GROUPS[1]] == [] == a[GROUPS[2]]


def test_bertscore_cache_is_used_and_recomputed_when_the_questions_change(tmp_path):
    rows, calls = [row("a", qid="1"), row("b", qid="2")], []

    def fake(preds, golds):
        calls.append(len(preds))
        return [0.5, 0.75]

    cache = tmp_path / "cache.json"
    assert bertscores(rows, "run", cache, compute=fake) == [50.0, 75.0]
    assert bertscores(rows, "run", cache, compute=fake) == [50.0, 75.0] and calls == [2]  # second call: from the cache
    assert json.loads(cache.read_text(encoding="utf-8"))["run"]["qids"] == ["1", "2"]
    bertscores(rows[:1], "run", cache, compute=lambda p, g: [0.1])  # different questions: recomputed
    assert json.loads(cache.read_text(encoding="utf-8"))["run"]["bert"] == [10.0]


def test_drop_difference_sign_and_significance():
    ng_a, ng_b = [80.0 + i % 3 for i in range(300)], [40.0 + i % 3 for i in range(300)]    # drops 40
    g_a, g_b = [90.0 + i % 3 for i in range(300)], [70.0 + i % 3 for i in range(300)]      # drops 20
    r = drop_difference(ng_a, ng_b, g_a, g_b, n_boot=2000)
    assert r["difference"] == pytest.approx(20.0) and r["significant"] and r["lo"] > 0
    same = drop_difference(ng_a, ng_b, ng_a, ng_b, n_boot=2000)
    assert same["difference"] == pytest.approx(0.0) and not same["significant"]
