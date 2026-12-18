"""HNSW build / save / load / search, with FAISS (default) or hnswlib.

FAISS is the default because it exposes per-search statistics
(``faiss.cvar.hnsw_stats``: distance computations and graph hops), which are the
cost measure used throughout the project. hnswlib is provided for cross-checking.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np

import faiss


@dataclass
class HNSWParams:
    M: int = 32
    ef_construction: int = 200
    backend: str = "faiss"  # "faiss" or "hnswlib"

    def tag(self) -> str:
        return f"hnsw_{self.backend}_M{self.M}_efc{self.ef_construction}"


class HNSWIndex:
    """Thin wrapper so the experiment scripts do not care which library is underneath."""

    def __init__(self, params: HNSWParams, metric: str, dim: int, index=None):
        self.params = params
        self.metric = metric
        self.dim = dim
        self.index = index
        self.build_seconds: float | None = None

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, base: np.ndarray, metric: str, params: HNSWParams, add_chunk: int = 200_000, log=print):
        n, d = base.shape
        self = cls(params, metric, d)
        t0 = time.time()
        if params.backend == "faiss":
            fm = faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT
            index = faiss.IndexHNSWFlat(d, params.M, fm)
            index.hnsw.efConstruction = params.ef_construction
            for b0 in range(0, n, add_chunk):
                index.add(np.ascontiguousarray(base[b0 : b0 + add_chunk], dtype="float32"))
                if log:
                    log(f"    added {min(b0 + add_chunk, n):,}/{n:,}  ({time.time() - t0:.0f}s)")
        elif params.backend == "hnswlib":
            import hnswlib

            index = hnswlib.Index(space="l2" if metric == "l2" else "ip", dim=d)
            index.init_index(max_elements=n, ef_construction=params.ef_construction, M=params.M, random_seed=100)
            index.set_num_threads(faiss.omp_get_max_threads())
            for b0 in range(0, n, add_chunk):
                chunk = np.ascontiguousarray(base[b0 : b0 + add_chunk], dtype="float32")
                index.add_items(chunk, np.arange(b0, b0 + len(chunk)))
                if log:
                    log(f"    added {min(b0 + add_chunk, n):,}/{n:,}  ({time.time() - t0:.0f}s)")
        else:
            raise ValueError(f"unknown backend {params.backend!r}")
        self.index = index
        self.build_seconds = time.time() - t0
        return self

    # ------------------------------------------------------------------ persistence
    def save(self, path_prefix: str) -> None:
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        if self.params.backend == "faiss":
            faiss.write_index(self.index, path_prefix + ".faiss")
        else:
            self.index.save_index(path_prefix + ".hnswlib")
        with open(path_prefix + ".json", "w") as f:
            json.dump(
                {
                    "M": self.params.M,
                    "ef_construction": self.params.ef_construction,
                    "backend": self.params.backend,
                    "metric": self.metric,
                    "dim": self.dim,
                    "build_seconds": self.build_seconds,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path_prefix: str):
        with open(path_prefix + ".json") as f:
            m = json.load(f)
        params = HNSWParams(M=m["M"], ef_construction=m["ef_construction"], backend=m["backend"])
        self = cls(params, m["metric"], m["dim"])
        self.build_seconds = m.get("build_seconds")
        if params.backend == "faiss":
            self.index = faiss.read_index(path_prefix + ".faiss")
        else:
            import hnswlib

            self.index = hnswlib.Index(space="l2" if m["metric"] == "l2" else "ip", dim=m["dim"])
            self.index.load_index(path_prefix + ".hnswlib")
        return self

    @staticmethod
    def exists(path_prefix: str) -> bool:
        return os.path.exists(path_prefix + ".json")

    # ------------------------------------------------------------------ search
    def search(self, queries: np.ndarray, k: int, ef: int) -> tuple[np.ndarray, np.ndarray]:
        """Batched (multi-threaded) search. Returns (D, I)."""
        q = np.ascontiguousarray(queries, dtype="float32")
        ef = max(ef, k)
        if self.params.backend == "faiss":
            p = faiss.SearchParametersHNSW()
            p.efSearch = ef
            return self.index.search(q, k, params=p)
        self.index.set_ef(ef)
        I, D = self.index.knn_query(q, k=k)
        return D, I.astype("int64")

    def search_per_query(self, queries: np.ndarray, k: int, ef: int) -> dict[str, np.ndarray]:
        """Search one query at a time, single-threaded, recording per-query cost.

        Returns dict with I, D, latency_us and (faiss only) ndis = distance
        computations and nhops = graph hops for each query.
        """
        q = np.ascontiguousarray(queries, dtype="float32")
        nq = len(q)
        ef = max(ef, k)
        I = np.empty((nq, k), dtype="int64")
        D = np.empty((nq, k), dtype="float32")
        lat = np.empty(nq, dtype="float64")
        ndis = np.full(nq, -1, dtype="int64")
        nhops = np.full(nq, -1, dtype="int64")
        if self.params.backend == "faiss":
            prev_threads = faiss.omp_get_max_threads()
            faiss.omp_set_num_threads(1)
            p = faiss.SearchParametersHNSW()
            p.efSearch = ef
            stats = faiss.cvar.hnsw_stats
            try:
                for i in range(nq):
                    stats.reset()
                    t0 = time.perf_counter()
                    Di, Ii = self.index.search(q[i : i + 1], k, params=p)
                    lat[i] = (time.perf_counter() - t0) * 1e6
                    I[i], D[i] = Ii[0], Di[0]
                    ndis[i], nhops[i] = stats.ndis, stats.nhops
            finally:
                faiss.omp_set_num_threads(prev_threads)
        else:
            self.index.set_ef(ef)
            self.index.set_num_threads(1)
            for i in range(nq):
                t0 = time.perf_counter()
                Ii, Di = self.index.knn_query(q[i : i + 1], k=k)
                lat[i] = (time.perf_counter() - t0) * 1e6
                I[i], D[i] = Ii[0], Di[0]
            self.index.set_num_threads(faiss.omp_get_max_threads())
        return {"I": I, "D": D, "latency_us": lat, "ndis": ndis, "nhops": nhops}
