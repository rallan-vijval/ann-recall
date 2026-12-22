"""Run a per-query Python function on several cores.

The Python search loop is single-threaded, so we split the queries across worker
processes. Workers are started with fork, so the big read-only arrays (graph, base
vectors, queries) set up in the parent before calling `parallel_map` are shared with
them instead of being copied.
"""

from __future__ import annotations

import multiprocessing as mp
import os


def default_workers() -> int:
    """Cores Slurm gave us (SLURM_CPUS_PER_TASK), else 1."""
    try:
        return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    except ValueError:
        return 1


def chunks(n: int, n_chunks: int) -> list[range]:
    n_chunks = max(1, min(n_chunks, n))
    bounds = [round(i * n / n_chunks) for i in range(n_chunks + 1)]
    return [range(bounds[i], bounds[i + 1]) for i in range(n_chunks) if bounds[i + 1] > bounds[i]]


def parallel_map(fn, items, workers: int, initializer=None, initargs=()):
    """map(fn, items) on `workers` processes (inline when workers <= 1). Keeps item order."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        if initializer is not None:
            initializer(*initargs)
        return [fn(x) for x in items]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(workers, len(items)), initializer=initializer, initargs=initargs) as pool:
        return pool.map(fn, items, chunksize=1)
