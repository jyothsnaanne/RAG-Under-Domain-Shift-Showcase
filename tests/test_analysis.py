"""U6 analysis helpers: bootstrap intervals and error categories (offline, no AWS)."""
import pytest

pytest.importorskip("numpy")

from rds.evaluation.analysis import categorize, mean_ci, paired_bootstrap, unpaired_bootstrap


def test_paired_bootstrap_detects_a_consistent_gain():
    a = [0.6 + 0.01 * (i % 5) for i in range(200)]
    b = [x - 0.05 for x in a]
    r = paired_bootstrap(a, b)
    assert r["significant"] and r["lo"] > 0 and r["p"] < 0.01
    assert r["diff"] == pytest.approx(0.05)


def test_paired_bootstrap_does_not_call_noise_significant():
    a = [1.0 if i % 2 else 0.0 for i in range(200)]
    b = [0.0 if i % 2 else 1.0 for i in range(200)]
    c = [1.0 if (i // 2) % 2 else 0.0 for i in range(200)]
    r = paired_bootstrap(a, c)  # a and c agree on half the questions: no real difference
    assert not r["significant"]
    assert r["lo"] <= 0 <= r["hi"]
    assert paired_bootstrap(a, b)["diff"] == pytest.approx(0.0)


def test_paired_bootstrap_is_deterministic_and_checks_length():
    a, b = [0.1, 0.9, 0.5, 0.7], [0.2, 0.4, 0.5, 0.6]
    assert paired_bootstrap(a, b, n_boot=500) == paired_bootstrap(a, b, n_boot=500)
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])


def test_unpaired_bootstrap_and_mean_ci():
    high = [0.8] * 100 + [0.9] * 100
    low = [0.3] * 100 + [0.4] * 100
    assert unpaired_bootstrap(high, low)["significant"]
    ci = mean_ci(high)
    assert ci["lo"] <= ci["mean"] <= ci["hi"]


def _row(pred, gold="the cause is ACE2 receptor binding in cells", hit=True):
    return {"pred": pred, "golds": [gold], "retrieval_hit": hit}


def test_categorize_each_branch():
    assert categorize(_row("ACE2 receptor binding in cells"), 0.9, 90.0) is None
    assert categorize(_row("x", hit=False), 0.0, 5.0) == "retrieval_miss"
    assert categorize(_row("I don't know"), 0.0, 5.0) == "abstained"
    assert categorize(_row("a different wording"), 0.2, 72.0) == "semantically_close"
    assert categorize(_row(" ".join(["word"] * 40)), 0.1, 20.0) == "too_long"
    assert categorize(_row("ACE2"), 0.2, 20.0) == "too_short"
    assert categorize(_row("a b c d e f g h"), 0.0, 10.0) == "wrong_answer"


def test_retrieval_miss_takes_priority_over_abstention():
    assert categorize(_row("I don't know", hit=False), 0.0, 0.0) == "retrieval_miss"
