"""Recall and recall-contract metrics."""

from __future__ import annotations

import numpy as np


def recall_at_k(I_pred: np.ndarray, I_gt: np.ndarray, k: int) -> np.ndarray:
    """Per-query Recall@k = |pred[:k] ∩ gt[:k]| / k.

    Note: ties at the k-th distance are ignored (standard practice for SIFT/GloVe).
    """
    pred = I_pred[:, :k]
    gt = I_gt[:, :k]
    out = np.empty(len(pred), dtype="float64")
    for i in range(len(pred)):
        out[i] = len(np.intersect1d(pred[i], gt[i], assume_unique=False)) / k
    return out


def contract_summary(recalls: np.ndarray, target: float) -> dict[str, float]:
    """Summary of how well a set of per-query recalls meets a declared target Rt.

    violation_rate: share of queries with recall < target (the main RQ1 metric)
    shortfall:      mean of max(0, target - recall) (how badly violations miss)
    """
    r = np.asarray(recalls, dtype="float64")
    return {
        "target": float(target),
        "mean_recall": float(r.mean()),
        "p5_recall": float(np.percentile(r, 5)),
        "p1_recall": float(np.percentile(r, 1)),
        "min_recall": float(r.min()),
        "violation_rate": float((r < target - 1e-12).mean()),
        "mean_shortfall": float(np.maximum(0.0, target - r).mean()),
    }


def windowed_violation_rate(recalls: np.ndarray, target: float, window: int = 500) -> np.ndarray:
    """Violation rate in consecutive windows of a query stream (for drift plots)."""
    v = (np.asarray(recalls) < target - 1e-12).astype("float64")
    n = len(v) // window
    return v[: n * window].reshape(n, window).mean(axis=1)


def min_ef_to_reach(recall_matrix: np.ndarray, efs: list[int], target: float) -> np.ndarray:
    """Per-query smallest ef in the sweep that reaches target recall (np.inf if none).

    recall_matrix has shape [n_queries, len(efs)], columns in the order of efs.
    This is the 'oracle' per-query budget: the best any adaptive method could do
    within the swept grid.
    """
    efs = np.asarray(efs)
    order = np.argsort(efs)
    ok = recall_matrix[:, order] >= target - 1e-12
    first = np.where(ok.any(axis=1), ok.argmax(axis=1), -1)
    out = np.where(first >= 0, efs[order][np.maximum(first, 0)], np.inf).astype("float64")
    return out
