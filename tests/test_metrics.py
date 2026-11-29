import numpy as np
import pytest

from catalog_lens.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from catalog_lens.eval.metrics import compute_metrics, macro_f1


def test_compute_metrics_by_hand():
    # true:  a a a b b c
    # pred:  a a b b c c
    # a: TP=2 FP=0 FN=1 -> P=1, R=2/3, F1=0.8
    # b: TP=1 FP=1 FN=1 -> P=0.5, R=0.5, F1=0.5
    # c: TP=1 FP=1 FN=0 -> P=0.5, R=1, F1=2/3
    # macro-F1 = (0.8 + 0.5 + 0.6667) / 3 = 0.6556
    y = list("aaabbc")
    p = list("aabbcc")
    m = compute_metrics(y, p, ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class"]["a"]["f1"] == pytest.approx(0.8)
    assert m["per_class"]["b"]["f1"] == pytest.approx(0.5)
    assert m["per_class"]["c"]["f1"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert m["confusion_matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]


def test_majority_macro_f1_is_low():
    y = ["a"] * 90 + ["b"] * 10
    p = ["a"] * 100
    # a: P=0.9 R=1 F1=0.947; b: F1=0 -> macro 0.474 although accuracy is 0.9
    assert macro_f1(y, p, ["a", "b"]) == pytest.approx((2 * 0.9 / 1.9) / 2)


f = lambda a, b: macro_f1(a, b, ["a", "b", "c"])
rng = np.random.default_rng(0)
Y = rng.choice(list("abc"), 300)
NOISY = np.where(rng.random(300) < 0.3, rng.choice(list("abc"), 300), Y)


def test_perfect_predictor_ci():
    assert bootstrap_ci(Y, Y, f, n=200) == (1.0, 1.0, 1.0)


def test_ci_contains_point():
    point, lo, hi = bootstrap_ci(Y, NOISY, f, n=200)
    assert lo <= point <= hi and lo < hi


def test_same_seed_same_result():
    assert bootstrap_ci(Y, NOISY, f, n=100, seed=7) == bootstrap_ci(Y, NOISY, f, n=100, seed=7)


def test_paired_diff():
    point, lo, hi, p = paired_bootstrap_diff(Y, Y, NOISY, f, n=200)
    assert point > 0 and lo > 0 and p == 0.0
