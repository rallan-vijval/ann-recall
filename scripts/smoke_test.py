#!/usr/bin/env python
"""End-to-end smoke test on a tiny synthetic dataset (no downloads, ~2 minutes on 4 cores).

Checks that the libraries import, that both HNSW backends build and search, that
recall is measured correctly against brute force, and that every script runs.

    python scripts/smoke_test.py            # uses a temporary data dir
    python scripts/smoke_test.py --keep     # keep data/results under $ANN_DATA_DIR
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def run(cmd: list[str], env: dict) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, *cmd], cwd=REPO, env=env, check=True)
    print(f"  ok ({time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="use $ANN_DATA_DIR/results instead of a temp dir")
    args = ap.parse_args()

    import faiss
    import h5py
    try:
        import hnswlib
    except ImportError:
        hnswlib = None
    import numpy as np
    import pandas
    import scipy

    print(f"host={platform.node()} python={platform.python_version()} cpus={os.cpu_count()} "
          f"slurm_job={os.environ.get('SLURM_JOB_ID', '-')} slurm_cpus={os.environ.get('SLURM_CPUS_PER_TASK', '-')}")
    print(f"numpy={np.__version__} faiss={faiss.__version__} hnswlib={'missing' if hnswlib is None else getattr(hnswlib, '__version__', 'ok')} "
          f"h5py={h5py.__version__} scipy={scipy.__version__} pandas={pandas.__version__} "
          f"faiss_threads={faiss.omp_get_max_threads()}")

    from annrecall.data import data_root

    env = dict(os.environ)
    tmp = None
    if not args.keep:
        tmp = tempfile.mkdtemp(prefix="annrecall-smoke-")
        env["ANN_DATA_DIR"] = os.path.join(tmp, "data")
        env["ANN_RESULTS_DIR"] = os.path.join(tmp, "results")
    print(f"data dir: {env.get('ANN_DATA_DIR') or data_root()}")

    run(["scripts/download_data.py", "synthetic", "--force", "--k-gt", "50"], env)
    run(["scripts/build_index.py", "synthetic", "--M", "16", "--efc", "100"], env)
    run(["scripts/run_baseline.py", "synthetic", "--M", "16", "--efc", "100", "--efs", "10,20,40,80,160",
         "--targets", "0.9,0.95", "--max-queries", "500"], env)
    if hnswlib is not None:
        run(["scripts/build_index.py", "synthetic", "--M", "16", "--efc", "100", "--backend", "hnswlib"], env)
        run(["scripts/run_baseline.py", "synthetic", "--M", "16", "--efc", "100", "--backend", "hnswlib",
             "--efs", "10,40,160", "--max-queries", "300"], env)
    else:
        print("\nhnswlib not installed: skipping the hnswlib backend checks")
    run(["scripts/make_shifted_queries.py", "synthetic", "noise", "--n", "500", "--k-gt", "50"], env)
    run(["scripts/make_shifted_queries.py", "synthetic", "topic", "--clusters", "10", "--n", "500", "--k-gt", "50"], env)
    run(["scripts/run_baseline.py", "synthetic", "--M", "16", "--efc", "100", "--efs", "10,40,160",
         "--eval-stream", "noise_ramp_0.3", "--max-queries", "500"], env)
    # DARTH: train the recall predictor, evaluate it, and the stream report (small settings)
    darth = ["--M", "16", "--efc", "100"]
    run(["scripts/train_darth.py", "synthetic", *darth, "--k", "50", "--ef", "256", "--max-queries", "400",
         "--workers", "2"], env)
    run(["scripts/train_darth.py", "synthetic", *darth, "--k", "50", "--ef", "256", "--max-queries", "400",
         "--workers", "2", "--seen-only", "topic_shift_c10"], env)
    run(["scripts/run_darth.py", "synthetic", *darth, "--model", "k50_ef256", "--max-queries", "200",
         "--targets", "0.9,0.95", "--deltas", "0,0.02", "--workers", "2"], env)
    run(["scripts/run_darth.py", "synthetic", *darth, "--model", "k50_ef256_seen-topic_shift_c10",
         "--eval-stream", "topic_shift_c10", "--targets", "0.9", "--workers", "2"], env)
    run(["scripts/stream_report.py", "synthetic", "topic_shift_c10", *darth, "--model",
         "k50_ef256_seen-topic_shift_c10", "--window", "100"], env)
    run(["scripts/run_controller.py", "synthetic", *darth, "--model", "k50_ef256_seen-topic_shift_c10",
         "--eval-stream", "topic_shift_c10", "--targets", "0.9", "--alphas", "0.1", "--audit-rates", "0.1",
         "--seeds", "1", "--cold", "--window", "100", "--workers", "2"], env)

    # sanity: recall at large ef should be near-perfect on this easy data
    os.environ.update({k: v for k, v in env.items() if k.startswith("ANN_")})
    from annrecall.data import Dataset, results_root

    ds = Dataset.load("synthetic")
    res = np.load(os.path.join(results_root(), "synthetic", "hnsw_faiss_M16_efc100", "test", "sweep_eval.npz"))
    top = res["recall"][:, -1].mean()
    low = res["recall"][:, 0].mean()
    print(f"\nRecall@10 at ef={res['efs'][0]}: {low:.3f}   at ef={res['efs'][-1]}: {top:.3f}  "
          f"(n_base={ds.meta['n_base']})")
    assert top > 0.97, f"recall at high ef unexpectedly low ({top:.3f})"
    assert top >= low, "recall should not decrease with ef"

    # the Python search loop (used by DARTH) must return exactly what FAISS returns
    import faiss

    from annrecall.graph import HNSWGraph
    from annrecall.hnsw import HNSWIndex

    idx = HNSWIndex.load(os.path.join(ds.path, "indexes", "hnsw_faiss_M16_efc100")).index
    g = HNSWGraph(idx, ds.base(mmap=False), ds.metric)
    q = ds.queries("test")[:100]
    p = faiss.SearchParametersHNSW()
    p.efSearch = 40
    _, I_f = idx.search(q, 10, params=p)
    same = np.mean([len(set(g.search(q[i], 10, 40)[0]) & set(I_f[i])) / 10 for i in range(len(q))])
    print(f"Python search vs FAISS at ef=40: {same:.4f} of results identical")
    assert same > 0.99, "Python HNSW search does not match FAISS"
    print("\nSMOKE TEST PASSED")
    if tmp:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
