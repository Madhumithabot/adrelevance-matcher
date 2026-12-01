from src import metrics

RANKED = ["a", "b", "c", "d"]
REL = {"a", "c"}


def test_precision_recall_f1():
    assert metrics.precision_at_k(RANKED, REL, 2) == 0.5
    assert metrics.recall_at_k(RANKED, REL, 2) == 0.5
    assert metrics.f1_at_k(RANKED, REL, 2) == 0.5


def test_reciprocal_rank_and_ap():
    assert metrics.reciprocal_rank(["x", "a"], REL) == 0.5
    assert abs(metrics.average_precision(RANKED, REL) - (1 + 2 / 3) / 2) < 1e-9


def test_ndcg_perfect_and_zero():
    assert metrics.ndcg_at_k(["a", "c", "b"], REL, 2) == 1.0
    assert metrics.ndcg_at_k(["x", "y"], REL, 2) == 0.0
