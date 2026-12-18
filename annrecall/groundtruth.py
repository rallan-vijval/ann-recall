"""Exact k-nearest-neighbour ground truth with FAISS brute force."""

from __future__ import annotations

import time

import faiss
import numpy as np


def _flat_index(dim: int, metric: str) -> faiss.Index:
    if metric == "l2":
        return faiss.IndexFlatL2(dim)
    if metric == "ip":
        return faiss.IndexFlatIP(dim)
    raise ValueError(f"unknown metric {metric!r} (use 'l2' or 'ip')")


def exact_knn(
    base: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: str,
    base_chunk: int = 2_000_000,
    query_chunk: int = 20_000,
    log=print,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact k-NN of every query over base. Returns (D [nq,k] float32, I [nq,k] int64).

    Base vectors are added in chunks so a memory-mapped base never has to be fully
    copied into RAM; results from chunks are merged with faiss.ResultHeap.
    For 'l2' distances are squared L2; for 'ip' they are inner products (larger = closer).
    """
    nq, d = queries.shape
    k = min(k, base.shape[0])
    queries = np.ascontiguousarray(queries, dtype="float32")
    keep_max = metric == "ip"
    t0 = time.time()
    D_all = np.empty((nq, k), dtype="float32")
    I_all = np.empty((nq, k), dtype="int64")
    for q0 in range(0, nq, query_chunk):
        q = queries[q0 : q0 + query_chunk]
        heap = faiss.ResultHeap(len(q), k, keep_max=keep_max)
        for b0 in range(0, base.shape[0], base_chunk):
            xb = np.ascontiguousarray(base[b0 : b0 + base_chunk], dtype="float32")
            index = _flat_index(d, metric)
            index.add(xb)
            D, I = index.search(q, k)
            I = np.where(I >= 0, I + b0, -1)
            heap.add_result(D, I)
        heap.finalize()
        D_all[q0 : q0 + len(q)] = heap.D
        I_all[q0 : q0 + len(q)] = heap.I
    if log is not None and time.time() - t0 > 5:
        log(f"    ground truth done in {time.time() - t0:.1f}s")
    return D_all, I_all
