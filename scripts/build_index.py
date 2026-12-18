#!/usr/bin/env python
"""Build an HNSW index for a prepared dataset and save it next to the data.

    python scripts/build_index.py sift1m --M 32 --efc 200
    python scripts/build_index.py glove100 --backend hnswlib

The index is written to $ANN_DATA_DIR/<dataset>/indexes/hnsw_<backend>_M<M>_efc<efc>.{faiss|hnswlib,json}
and is reused by run_baseline.py.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import faiss  # noqa: E402

from annrecall.data import Dataset  # noqa: E402
from annrecall.hnsw import HNSWIndex, HNSWParams  # noqa: E402


def index_prefix(ds: Dataset, params: HNSWParams) -> str:
    return os.path.join(ds.path, "indexes", params.tag())


def get_or_build(ds: Dataset, params: HNSWParams, rebuild: bool = False, log=print) -> HNSWIndex:
    prefix = index_prefix(ds, params)
    if HNSWIndex.exists(prefix) and not rebuild:
        log(f"loading index {prefix}")
        t0 = time.time()
        idx = HNSWIndex.load(prefix)
        log(f"  loaded in {time.time() - t0:.1f}s")
        return idx
    log(f"building {params.tag()} on {ds.name} ({ds.meta['n_base']:,} x {ds.dim}, {ds.metric}) "
        f"with {faiss.omp_get_max_threads()} threads")
    idx = HNSWIndex.build(ds.base(), ds.metric, params, log=log)
    log(f"  built in {idx.build_seconds:.0f}s; saving to {prefix}")
    idx.save(prefix)
    return idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200, help="efConstruction")
    ap.add_argument("--backend", choices=["faiss", "hnswlib"], default="faiss")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    ds = Dataset.load(args.dataset, args.root)
    get_or_build(ds, HNSWParams(args.M, args.efc, args.backend), rebuild=args.rebuild)


if __name__ == "__main__":
    main()
