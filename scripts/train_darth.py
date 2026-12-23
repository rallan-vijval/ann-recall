#!/usr/bin/env python
"""Train DARTH's recall predictor on the training queries of a dataset.

    python scripts/train_darth.py sift1m --k 50
    python scripts/train_darth.py sift1m --k 50 --seen-only topic_shift_c20     # for scenario S3
    python scripts/train_darth.py t2i1m --k 50 --train-stream image_queries --train-slice 10000:20000 --tag k50_ef1024_img

What it does
------------
1. Loads the HNSW index built by build_index.py and reads its graph into Python.
2. Runs a full search (efSearch = --ef, no early stop) for every training query, logging
   DARTH's 11 features and the true recall of the current top-k after every expansion.
3. Holds out 10% of the training *queries* (not rows) to report how well the model
   predicts recall (MAE, R^2), and fits the LightGBM model on the other 90%.
4. Saves the model and its settings, including dists(Rt) for the check-interval heuristic.

--seen-only STREAM trains only on training queries whose k-means cluster is in the
"seen" half of a topic-shift stream (from make_shifted_queries.py ... topic), so the
second half of that stream is genuinely new to the model.

--train-stream NAME --train-slice A:B trains on queries A..B-1 of a stream instead of the
training queries. For S2 on t2i1m this trains on held-out *image* queries (image_queries
10000:20000), so the cross-modal stream (built from image_queries 0:10000 and text queries)
starts in-distribution and drifts to text queries the model has never seen.

Output: results/<dataset>/<index-tag>/darth_models/<tag>/{model.txt, meta.json, train_logs.npz}
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from annrecall import darth  # noqa: E402
from annrecall.data import Dataset, results_root  # noqa: E402
from annrecall.graph import FEATURE_NAMES, HNSWGraph  # noqa: E402
from annrecall.hnsw import HNSWParams  # noqa: E402
from annrecall.parallel import chunks, default_workers, parallel_map  # noqa: E402
from build_index import get_or_build  # noqa: E402

G: dict = {}  # shared with forked workers


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _work(idx: range):
    g, Q, GT, a = G["graph"], G["Q"], G["GT"], G["args"]
    rng = np.random.default_rng(a.seed + idx.start)
    Xs, ys, firsts, frec, fnd, qid = [], [], [], [], [], []
    for i in idx:
        X, y, first, r, nd = darth.log_training_query(g, Q[i], GT[i], a.k, a.ef, a.rows_per_query, rng)
        Xs.append(X), ys.append(y), firsts.append(first), frec.append(r), fnd.append(nd)
        qid.append(np.full(len(y), i, dtype="int32"))
    return (np.concatenate(Xs), np.concatenate(ys), np.stack(firsts), np.array(frec), np.array(fnd),
            np.concatenate(qid))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--k", type=int, default=50, help="Recall@k the model predicts (must match evaluation)")
    ap.add_argument("--ef", type=int, default=1024, help="efSearch of the full searches (DARTH's search width cap)")
    ap.add_argument("--rows-per-query", type=int, default=300, help="max training rows kept per query (0 = all)")
    ap.add_argument("--max-queries", type=int, default=0, help="cap on training queries (0 = all)")
    ap.add_argument("--seen-only", default=None, metavar="STREAM",
                    help="train only on training queries in the seen clusters of this topic stream")
    ap.add_argument("--train-stream", default=None, metavar="NAME",
                    help="train on queries from this stream instead of the training queries")
    ap.add_argument("--train-slice", default=None, metavar="A:B", help="with --train-stream: use queries A..B-1")
    ap.add_argument("--n-estimators", type=int, default=100)
    ap.add_argument("--learning-rate", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--tag", default=None, help="model name (default k<k>_ef<ef>[_seen-<stream>])")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    ds = Dataset.load(args.dataset, args.root)
    params = HNSWParams(args.M, args.efc, "faiss")
    index = get_or_build(ds, params, log=log)
    log("reading the HNSW graph into Python")
    graph = HNSWGraph(index.index, ds.base(mmap=False), ds.metric)

    if args.train_stream:
        st = ds.stream(args.train_stream)
        Q, GT = st["queries"].astype("float32"), st["gt_I"]
        source = f"stream:{args.train_stream}"
    else:
        Q = ds.queries("train").astype("float32")
        GT = ds.groundtruth("train")[0]
        source = "train"
    if GT.shape[1] < args.k:
        sys.exit(f"ground truth has depth {GT.shape[1]} < k={args.k}")
    sel = np.arange(len(Q))
    if args.train_slice:
        a0, b0 = (int(x) for x in args.train_slice.split(":"))
        sel = sel[a0:b0]
        log(f"--train-slice {args.train_slice}: {len(sel)} queries from {source}")
    if args.seen_only:
        seen = np.load(os.path.join(ds.stream_dir(args.seen_only), "train_seen.npy"))
        sel = sel[seen]
        log(f"--seen-only {args.seen_only}: {len(sel)} of {len(Q)} training queries are in seen clusters")
    if args.max_queries:
        sel = sel[: args.max_queries]
    Q, GT = Q[sel], GT[sel]

    G.update(graph=graph, Q=Q, GT=GT, args=args)
    log(f"logging full searches (k={args.k}, ef={args.ef}) for {len(Q)} training queries on {args.workers} workers")
    t0 = time.time()
    parts = parallel_map(_work, chunks(len(Q), args.workers * 4), args.workers)
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    first = np.concatenate([p[2] for p in parts])
    frec = np.concatenate([p[3] for p in parts])
    fnd = np.concatenate([p[4] for p in parts])
    qid = np.concatenate([p[5] for p in parts])
    log(f"  {len(y):,} rows in {time.time() - t0:.0f}s; full search: mean recall {frec.mean():.4f}, "
        f"mean distance computations {fnd.mean():.0f}")

    # hold out 10% of queries to measure prediction quality
    rng = np.random.default_rng(args.seed)
    val_q = rng.choice(len(Q), size=max(1, len(Q) // 10), replace=False)
    is_val = np.isin(qid, val_q)
    log(f"training LightGBM ({args.n_estimators} trees, lr {args.learning_rate}) on {(~is_val).sum():,} rows")
    booster = darth.train_predictor(X[~is_val], y[~is_val], args.n_estimators, args.learning_rate,
                                    num_threads=args.workers, seed=args.seed)
    pred = booster.predict(X[is_val], num_threads=args.workers)
    err = pred - y[is_val]
    ss_res, ss_tot = float((err ** 2).sum()), float(((y[is_val] - y[is_val].mean()) ** 2).sum())
    val = {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
           "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
           "mean_overprediction": float(np.maximum(err, 0).mean()), "n_rows": int(is_val.sum()),
           "n_queries": int(len(val_q))}
    log(f"  held-out queries: MAE {val['mae']:.4f}  RMSE {val['rmse']:.4f}  R^2 {val['r2']:.3f}")
    imp = dict(zip(FEATURE_NAMES, booster.feature_importance("gain").round(1).tolist()))

    dists = {f"{r:.2f}": darth.dists_for_target(first, fnd, float(r)) for r in darth.RECALL_GRID}
    tag = args.tag or f"k{args.k}_ef{args.ef}" + (f"_seen-{args.seen_only}" if args.seen_only else "")
    out = darth.model_dir(os.path.join(results_root(), ds.name, params.tag()), tag)
    meta = {
        "dataset": ds.name, "index": params.tag(), "metric": ds.metric, "k": args.k, "ef": args.ef,
        "n_train_queries": int(len(Q)), "seen_only": args.seen_only, "train_source": source,
        "train_slice": args.train_slice, "rows": int(len(y)),
        "rows_per_query": args.rows_per_query, "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate, "features": FEATURE_NAMES, "validation": val,
        "feature_importance_gain": imp, "full_search": {"mean_recall": float(frec.mean()),
                                                         "mean_ndis": float(fnd.mean())},
        "dists": dists, "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    darth.save_model(out, booster, meta)
    np.savez_compressed(os.path.join(out, "train_logs.npz"), first_ndis=first, final_recall=frec,
                        final_ndis=fnd, recall_grid=darth.RECALL_GRID, train_query_ids=sel,
                        val_query_ids=sel[val_q])
    log(f"dists(Rt): " + ", ".join(f"{r}: {dists[r]:.0f}" for r in ("0.80", "0.90", "0.95", "0.99")))
    log(f"model saved to {out}")


if __name__ == "__main__":
    main()
