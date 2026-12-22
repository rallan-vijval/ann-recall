"""DARTH (Chatzakis, Papakonstantinou & Palpanas, SIGMOD 2026) re-implemented in Python.

Idea: while an HNSW search runs, periodically compute 11 cheap features of the search
state and ask a LightGBM model "what is the recall of the current top-k right now?".
Stop as soon as the predicted recall reaches the declared target Rt.

This module provides:
  * log_training_query  run one full search and record (features -> true recall) rows
  * train_predictor     fit the LightGBM regressor (DARTH: 100 trees, learning rate 0.1)
  * DarthStopper        the early-termination rule, with DARTH's adaptive check interval
                        and an optional safety margin delta (stop when prediction >= Rt + delta;
                        delta = 0 is plain DARTH, the audited controller will move delta)
  * OracleStopper       stops the first time the *true* recall reaches Rt (a perfect
                        predictor; the cheapest any recall-predicting method could be)

Differences from the paper, on purpose and documented in the report:
  * training rows are logged after every base-layer *expansion* (one node popped, all its
    neighbours scored) rather than after every single distance computation, and at most
    `rows_per_query` rows are kept per training query (uniformly at random);
  * the check interval is measured in distance computations, as in the paper:
        next interval = mpi + (ipi - mpi) * (Rt' - Rp),   Rt' = Rt + delta,
    with ipi = dists(Rt')/2 and mpi = dists(Rt')/10, where dists(Rt') is the mean number of
    distance computations training queries needed to first reach Rt'.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .graph import FEATURE_NAMES, N_FEATURES, HNSWGraph, SearchState

# Recall levels at which we record "distance computations needed to first reach this recall"
# for every training query. Used for the dists(Rt) heuristic and for diagnostics.
RECALL_GRID = np.round(np.arange(0.50, 1.0001, 0.01), 2)


# --------------------------------------------------------------------------- training data
def log_training_query(graph: HNSWGraph, q: np.ndarray, gt: np.ndarray, k: int, ef: int,
                       rows_per_query: int, rng: np.random.Generator):
    """Run a full (no early stop) search and return its training rows.

    Returns (X [r, 11], y [r], first_ndis [len(RECALL_GRID)], final_recall, final_ndis):
      X, y        features and the true recall at that moment, for r <= rows_per_query steps
      first_ndis  for each level in RECALL_GRID, distance computations when the recall first
                  reached it (np.inf if never reached)
    """
    feats, labels = [], []
    first = np.full(len(RECALL_GRID), np.inf)

    def on_step(st: SearchState) -> None:
        r = st.recall()
        feats.append(st.features())
        labels.append(r)
        newly = (first == np.inf) & (RECALL_GRID <= r + 1e-12)
        if newly.any():
            first[newly] = st.ndis

    _, _, st, _ = graph.search(q, k, ef, gt=gt, on_step=on_step)
    X = np.asarray(feats, dtype="float32").reshape(-1, N_FEATURES)
    y = np.asarray(labels, dtype="float32")
    if rows_per_query and len(y) > rows_per_query:
        keep = np.sort(rng.choice(len(y), size=rows_per_query, replace=False))
        X, y = X[keep], y[keep]
    return X, y, first, st.recall(), st.ndis


def dists_for_target(first_ndis: np.ndarray, final_ndis: np.ndarray, target: float) -> float:
    """dists(Rt): mean distance computations training queries needed to first reach `target`.

    first_ndis is [n_queries, len(RECALL_GRID)]; queries that never reach the target count
    with their final (full-search) cost. Targets between grid points use the next grid
    point up.
    """
    j = int(np.searchsorted(RECALL_GRID, min(target, 1.0) - 1e-9))
    j = min(j, len(RECALL_GRID) - 1)
    col = first_ndis[:, j]
    col = np.where(np.isfinite(col), col, final_ndis)
    return float(col.mean())


def train_predictor(X: np.ndarray, y: np.ndarray, n_estimators: int = 100,
                    learning_rate: float = 0.1, num_threads: int = 0, seed: int = 0):
    """LightGBM GBDT regressor with DARTH's settings. Returns a lightgbm.Booster."""
    import lightgbm as lgb

    params = {
        "objective": "regression",
        "learning_rate": learning_rate,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "seed": seed,
        "verbosity": -1,
        "num_threads": num_threads,
    }
    ds = lgb.Dataset(X, label=y, feature_name=FEATURE_NAMES, free_raw_data=True)
    return lgb.train(params, ds, num_boost_round=n_estimators)


# --------------------------------------------------------------------------- stop rules
class OracleStopper:
    """Stop the first time the true recall reaches the target (needs ground truth in search)."""

    def __init__(self, target: float):
        self.target = target

    def __call__(self, st: SearchState) -> bool:
        return st.hits >= self.target * st.k - 1e-9


def shortfall_goal(target: float, delta: float) -> float:
    """Stopping threshold with the margin on the shortfall scale.

    Stop when the predicted shortfall 1 - p is at most (1 - Rt) * exp(-delta), i.e. when
    p >= 1 - (1 - Rt) * exp(-delta). delta = 0 is plain DARTH; delta > 0 is stricter,
    delta < 0 looser. Unlike the additive goal Rt + delta, this never reaches 1, so a large
    margin makes searches longer instead of switching early stopping off entirely.
    """
    return 1.0 - (1.0 - target) * float(np.exp(-delta))


class DarthStopper:
    """DARTH's early-termination rule.

    Asks the model for a recall prediction every `interval` distance computations; stops
    when the prediction is at least the goal (default Rt + delta; pass `goal` to use another
    margin, e.g. shortfall_goal). After each call the next interval is
        mpi + (ipi - mpi) * (goal - prediction),  clipped to [mpi, ipi],
    so checks get more frequent as the prediction approaches the goal.
    """

    def __init__(self, booster, target: float, ipi: float, mpi: float, delta: float = 0.0,
                 goal: float | None = None):
        self.booster = booster
        self.goal = goal if goal is not None else target + delta
        self.ipi = max(1.0, float(ipi))
        self.mpi = max(1.0, min(float(mpi), self.ipi))
        self.next_check = self.ipi
        self.calls = 0
        self.last_pred = np.nan

    def __call__(self, st: SearchState) -> bool:
        if st.ndis < self.next_check:
            return False
        p = float(self.booster.predict(st.features().reshape(1, -1), num_threads=1)[0])
        self.calls += 1
        self.last_pred = p
        if p >= self.goal:
            return True
        gap = min(max(self.goal - p, 0.0), 1.0)
        self.next_check = st.ndis + min(self.ipi, self.mpi + (self.ipi - self.mpi) * gap)
        return False


# --------------------------------------------------------------------------- model files
def model_dir(results_dir: str, tag: str) -> str:
    return os.path.join(results_dir, "darth_models", tag)


def save_model(path: str, booster, meta: dict) -> None:
    os.makedirs(path, exist_ok=True)
    booster.save_model(os.path.join(path, "model.txt"))
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def load_model(path: str):
    import lightgbm as lgb

    booster = lgb.Booster(model_file=os.path.join(path, "model.txt"))
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    return booster, meta
