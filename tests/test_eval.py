import numpy as np
from sklearn.metrics import f1_score

from eval import common
from eval.cuad import relevant, token_f1
from eval.unfair_tos import EN, parse


def test_thresholds_are_chosen_on_given_data_only():
    y = np.array([[0], [0], [1], [1]])
    s = np.array([[0.1], [0.2], [0.8], [0.9]])
    th = common.best_thresholds(y, s)
    assert 0.2 < th[0] <= 0.8


def test_bootstrap_is_paired_and_deterministic():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = y.copy()
    p[:20] = 1 - p[:20]
    f = lambda a, b: f1_score(a, b, zero_division=0)  # noqa: E731
    a, b = common.bootstrap(f, y, p, n=200, ref=y), common.bootstrap(f, y, p, n=200, ref=y)
    assert a == b
    assert a["ci95"][0] <= a["value"] <= a["ci95"][1]
    assert a["diff_vs_ref"]["value"] < 0 and a["diff_vs_ref"]["ci95"][1] < 0


def test_fit_classical_tfidf_learns_separable_task():
    X = ["refund denied always", "we may terminate anytime", "hello friend", "nice weather today"] * 10
    y = np.array([[1], [1], [0], [0]] * 10)
    predict, C, th = common.fit_classical("tfidf", "lr", X, y, X, y)
    P, _ = predict(["we may terminate anytime", "hello friend"])
    assert P[:, 0].tolist() == [True, False] and C in common.C_GRID


def test_llm_parse_counts_invalid_and_out_of_schema():
    stats = {"invalid_outputs": 0, "out_of_schema": 0}
    got = parse({"results": [{"id": 1, "labels": [EN[0], "Made up"]}, {"id": 99, "labels": []}, "x"]},
                [{"id": 1}, {"id": 2}], stats)
    assert got[1].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    assert stats == {"invalid_outputs": 2, "out_of_schema": 1}


def test_cuad_helpers():
    assert token_f1("the term is five years", "term is five years") > 0.8
    assert token_f1("", "x") == 0.0
    assert relevant("... This Agreement shall be governed by the laws of Delaware. ...", ["governed by the laws of Delaware"])
