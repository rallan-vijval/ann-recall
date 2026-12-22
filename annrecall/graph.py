"""HNSW search re-implemented in Python over a FAISS-built graph, with DARTH-style hooks.

FAISS's own search is a black box: it cannot report what the search looks like halfway
through, and it cannot be stopped early. DARTH needs both, so this module reads the graph
that FAISS built and runs the same best-first search in Python.

What the search tracks while it runs (all updated incrementally, so they are cheap):
  * ndis      distance computations so far (upper layers included, as in faiss hnsw_stats)
  * nstep     base-layer expansions (nodes popped from the candidate queue)
  * ninserts  insertions into the current top-k result set R
  * R         a max-heap with the k best (distance, id) pairs seen so far. R is always
              the top-k of the ef-sized working set W, so it is the answer returned if
              the search stopped right now.
  * hits      how many ids in R are true top-k neighbours (only when ground truth is
              given), i.e. the current recall is hits / k.

A *stop policy* decides, after each expansion, whether to stop. The policies live in
annrecall/darth.py (plain HNSW, oracle, DARTH predictor); this module only runs the loop.

Distances: squared L2 for "l2" (as FAISS reports them), and negative inner product for
"ip", so smaller is always closer.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

import faiss

# Order of the 11 DARTH features (DARTH paper, Table 1).
FEATURE_NAMES = [
    "nstep", "ndis", "ninserts",                     # index features
    "firstNN", "closestNN", "furthestNN",            # NN distance features
    "avg", "var", "med", "perc25", "perc75",         # NN stats over the current top-k distances
]
N_FEATURES = len(FEATURE_NAMES)


@dataclass
class SearchState:
    """Read-only view of a running search, handed to the stop policy after every expansion."""

    k: int
    nstep: int = 0
    ndis: int = 0
    ninserts: int = 0
    first_nn: float = np.inf
    closest: float = np.inf
    R: list | None = None            # max-heap of (-dist, id), at most k entries
    hits: int = 0                    # true neighbours currently in R (needs ground truth)

    def recall(self) -> float:
        return self.hits / self.k

    def features(self) -> np.ndarray:
        """The 11 DARTH features for the current state, as a float64 vector."""
        d = -np.fromiter((e[0] for e in self.R), dtype="float64", count=len(self.R))
        furthest = float(d.max()) if len(self.R) >= self.k else np.inf
        if len(d) == 0:
            stats = (0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            p25, med, p75 = np.percentile(d, (25, 50, 75))
            stats = (float(d.mean()), float(d.var()), float(med), float(p25), float(p75))
        # inf (fewer than k results yet) is replaced by the largest finite value seen, so the
        # model never sees inf; at that stage the search is far from any recall target anyway.
        if not np.isfinite(furthest):
            furthest = float(d.max()) if len(d) else 0.0
        return np.array([self.nstep, self.ndis, self.ninserts, self.first_nn, self.closest,
                         furthest, *stats], dtype="float64")


class HNSWGraph:
    """The bottom-up adjacency lists of a faiss.IndexHNSWFlat, plus the base vectors."""

    def __init__(self, index, base: np.ndarray, metric: str):
        index = faiss.downcast_index(index)
        h = index.hnsw
        self.neighbors = faiss.vector_to_array(h.neighbors).astype("int32")
        self.offsets = faiss.vector_to_array(h.offsets).astype("int64")
        self.cum = faiss.vector_to_array(h.cum_nneighbor_per_level).astype("int64")
        self.levels = faiss.vector_to_array(h.levels).astype("int64")  # number of levels per node
        self.entry_point = int(h.entry_point)
        self.max_level = int(h.max_level)
        self.metric = metric
        self.X = np.ascontiguousarray(base, dtype="float32")
        self.n = len(self.X)
        if len(self.levels) != self.n:
            raise ValueError(f"graph has {len(self.levels)} nodes but base has {self.n} vectors")
        # visited marks are reused across queries: node v is visited in query t iff tag[v] == t
        self._tag = np.zeros(self.n, dtype="int64")
        self._t = 0

    # ------------------------------------------------------------------ helpers
    def neighbors_of(self, v: int, level: int) -> np.ndarray:
        o = self.offsets[v]
        nb = self.neighbors[o + self.cum[level]: o + self.cum[level + 1]]
        return nb[nb >= 0]

    def _dist(self, q: np.ndarray, ids: np.ndarray) -> np.ndarray:
        x = self.X[ids]
        if self.metric == "l2":
            diff = x - q
            return np.einsum("ij,ij->i", diff, diff)
        return -(x @ q)

    # ------------------------------------------------------------------ search
    def search(self, q: np.ndarray, k: int, ef: int, stop=None, gt: np.ndarray | None = None,
               on_step=None):
        """Best-first HNSW search.

        q        query vector
        k        number of results
        ef       size of the working set W (efSearch); the search ends naturally when the
                 closest unexpanded candidate is farther than the worst member of a full W
        stop     optional callable(state) -> bool, asked after every base-layer expansion;
                 returning True ends the search early (DARTH-style early termination)
        gt       optional true top-k ids, so state.hits / state.recall() are tracked
        on_step  optional callable(state), called after every expansion (feature logging)

        Returns (ids sorted by distance, distances, final state, stopped_early).
        """
        q = np.asarray(q, dtype="float32")
        ef = max(ef, k)
        self._t += 1
        t, tag = self._t, self._tag
        gt_set = set(int(i) for i in gt[:k]) if gt is not None else None
        st = SearchState(k=k, R=[])

        # ---- upper layers: greedy descent, one node at a time (faiss greedy_update_nearest)
        cur = self.entry_point
        d_cur = float(self._dist(q, np.array([cur]))[0])
        st.ndis += 1
        for level in range(self.max_level, 0, -1):
            improved = True
            while improved:
                improved = False
                nb = self.neighbors_of(cur, level)
                if len(nb) == 0:
                    break
                dn = self._dist(q, nb)
                st.ndis += len(nb)
                j = int(np.argmin(dn))
                if dn[j] < d_cur:
                    cur, d_cur, improved = int(nb[j]), float(dn[j]), True

        # ---- base layer: best-first search with working set W (size ef)
        st.first_nn = d_cur
        cand = [(d_cur, cur)]               # min-heap of nodes to expand
        W = [(-d_cur, cur)]                 # max-heap, the ef best seen so far
        tag[cur] = t
        self._offer(st, d_cur, cur, gt_set)
        stopped = False
        while cand:
            d_c, c = heapq.heappop(cand)
            if len(W) >= ef and d_c > -W[0][0]:
                break                       # natural end: nothing left can improve W
            st.nstep += 1
            nb = self.neighbors_of(c, 0)
            nb = nb[tag[nb] != t]
            if len(nb):
                tag[nb] = t
                dn = self._dist(q, nb)
                st.ndis += len(nb)
                for dv, v in zip(dn.tolist(), nb.tolist()):
                    if len(W) < ef or dv < -W[0][0]:
                        heapq.heappush(cand, (dv, v))
                        heapq.heappush(W, (-dv, v))
                        if len(W) > ef:
                            heapq.heappop(W)
                        self._offer(st, dv, v, gt_set)
            if on_step is not None:
                on_step(st)
            if stop is not None and stop(st):
                stopped = bool(cand)        # stopping when nothing is left is not "early"
                break

        res = sorted((-nd, i) for nd, i in st.R)
        ids = np.array([i for _, i in res], dtype="int64")
        dists = np.array([d for d, _ in res], dtype="float32")
        return ids, dists, st, stopped

    @staticmethod
    def _offer(st: SearchState, d: float, v: int, gt_set) -> None:
        """Insert (d, v) into the top-k set R if it qualifies; keep hits up to date."""
        R = st.R
        if len(R) < st.k:
            heapq.heappush(R, (-d, v))
        elif d < -R[0][0]:
            _, out = heapq.heapreplace(R, (-d, v))
            if gt_set is not None and out in gt_set:
                st.hits -= 1
        else:
            return
        st.ninserts += 1
        if d < st.closest:
            st.closest = d
        if gt_set is not None and v in gt_set:
            st.hits += 1
