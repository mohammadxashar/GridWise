"""Evaluation metrics. All functions take real predictions and real results;
nothing here produces numbers on its own."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def to_unique_ranking(scores, ascending: bool = True, tiebreak=None) -> np.ndarray:
    """Convert scores to a unique 1..N ranking.

    Ties are broken by `tiebreak` (lower wins) then by original index, so the
    output is always a permutation of 1..N.
    """
    s = np.asarray(scores, dtype=float)
    if np.isnan(s).any():
        raise ValueError("NaN in scores")
    tb = np.zeros(len(s)) if tiebreak is None else np.asarray(tiebreak, dtype=float)
    key = s if ascending else -s
    order = np.lexsort((np.arange(len(s)), tb, key))
    ranks = np.empty(len(s), dtype=int)
    ranks[order] = np.arange(1, len(s) + 1)
    return ranks


def ranking_metrics(actual_pos, predicted_pos) -> dict[str, float]:
    a, p = np.asarray(actual_pos, float), np.asarray(predicted_pos, float)
    if a.shape != p.shape or len(a) < 2:
        raise ValueError("Need two equal-length rankings with at least 2 drivers")
    top = lambda k: len(set(np.where(a <= k)[0]) & set(np.where(p <= k)[0])) / k
    return {
        "spearman": float(spearmanr(a, p).statistic),
        "kendall_tau": float(kendalltau(a, p).statistic),
        "mean_abs_position_error": float(np.mean(np.abs(a - p))),
        "top3_overlap": top(3),
        "top5_overlap": top(5),
        "exact_position_accuracy": float(np.mean(a == p)),
    }
