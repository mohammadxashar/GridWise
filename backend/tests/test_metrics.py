import numpy as np
import pytest

from app.ml.metrics import ranking_metrics, to_unique_ranking


def test_unique_ranking_with_ties():
    r = to_unique_ranking([1.0, 1.0, 0.5, 2.0, 2.0])
    assert sorted(r) == [1, 2, 3, 4, 5]
    assert r[2] == 1


def test_unique_ranking_rejects_nan():
    with pytest.raises(ValueError):
        to_unique_ranking([1.0, float("nan")])


def test_perfect_and_reversed_ranking():
    a = np.arange(1, 21)
    m = ranking_metrics(a, a)
    assert m["spearman"] == 1 and m["kendall_tau"] == 1 and m["exact_position_accuracy"] == 1
    assert m["top3_overlap"] == 1 and m["mean_abs_position_error"] == 0
    r = ranking_metrics(a, a[::-1])
    assert r["spearman"] == -1 and r["top3_overlap"] == 0
