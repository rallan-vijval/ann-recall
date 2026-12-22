#!/usr/bin/env python
"""Baseline HNSW experiment: efSearch sweep + per-query recall + recall-contract baselines.

    python scripts/run_baseline.py sift1m
    python scripts/run_baseline.py sift1m --k 50 --targets 0.9,0.95,0.99   # use k>=50 for targets >= 0.95
    python scripts/run_baseline.py t2i1m --eval-stream image_queries

What it does
------------
1. Loads (or builds) the HNSW index.
2. For the train queries and the evaluation queries, searches every query at every
   efSearch in --efs, one query at a time, single-threaded, recording per-query
   Recall@k, distance computations (ndis), graph hops and latency.
   Also records batched multi-threaded QPS for each ef.
3. For each declared recall target Rt in --targets, evaluates three baselines on the
   evaluation queries:
     fixed_ef_mean   smallest ef whose *mean* train recall >= Rt   (what people usually tune)
     fixed_ef_alpha  smallest ef whose train violation rate <= alpha (conservative; same α as the controller)
     oracle          per-query smallest ef in the grid reaching Rt (lower bound on cost for any adaptive method)
   and reports violation rate, p5 recall and mean distance computations.

Outputs (in results/<dataset>/<index-tag>/):
    sweep_<split>.npz     per-query matrices: recall, ndis, nhops, latency_us  [n_queries, n_efs]
    sweep_summary.csv     one row per (split, ef)
    contract.csv          one row per (target, method)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

from annrecall.data import Dataset, results_root  # noqa: E402
from annrecall.hnsw import HNSWParams  # noqa: E402
from annrecall.metrics import contract_summary, min_ef_to_reach, recall_at_k  # noqa: E402
from build_index import get_or_build  # noqa: E402

DEFAULT_EFS = "10,16,24,32,48,64,96,128,192,256,384,512,768,1024"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sweep(index, queries, gt_I, k, efs, per_query=True):
    nq = len(queries)
    R = np.zeros((nq, len(efs)))
    ND = np.full((nq, len(efs)), -1, dtype="int64")
    NH = np.full((nq, len(efs)), -1, dtype="int64")
    LAT = np.full((nq, len(efs)), np.nan)
    qps = np.zeros(len(efs))
    for j, ef in enumerate(efs):
        t0 = time.perf_counter()
        _, I_batch = index.search(queries, k, ef)
        qps[j] = nq / (time.perf_counter() - t0)
        if per_query:
            out = index.search_per_query(queries, k, ef)
            I = out["I"]
            ND[:, j], NH[:, j], LAT[:, j] = out["ndis"], out["nhops"], out["latency_us"]
        else:
            I = I_batch
        R[:, j] = recall_at_k(I, gt_I, k)
        log(f"    ef={ef:5d}  recall@{k}={R[:, j].mean():.4f}  p5={np.percentile(R[:, j], 5):.3f}"
            + (f"  ndis={ND[:, j].mean():8.0f}  lat={np.nanmean(LAT[:, j]):7.0f}us" if per_query else "")
            + f"  batchQPS={qps[j]:9.0f}")
    return {"recall": R, "ndis": ND, "nhops": NH, "latency_us": LAT, "qps": qps}


def contract_table(train, test, efs, targets, alpha):
    efs = np.asarray(efs)
    rows = []
    for Rt in targets:
        # fixed ef tuned on mean train recall
        mean_ok = np.where(train["recall"].mean(axis=0) >= Rt)[0]
        # fixed ef tuned so that train violation rate <= alpha
        viol = (train["recall"] < Rt - 1e-12).mean(axis=0)
        alpha_ok = np.where(viol <= alpha)[0]
        for method, cand in (("fixed_ef_mean", mean_ok), ("fixed_ef_alpha", alpha_ok)):
            if len(cand) == 0:
                rows.append({"method": method, "target": Rt, "ef": np.nan, "note": "no ef in grid reaches target on train"})
                continue
            j = int(cand[0])
            r = contract_summary(test["recall"][:, j], Rt)
            r.update(method=method, ef=int(efs[j]), mean_ndis=float(test["ndis"][:, j].mean()),
                     mean_latency_us=float(np.nanmean(test["latency_us"][:, j])))
            rows.append(r)
        # per-query oracle within the grid
        need = min_ef_to_reach(test["recall"], list(efs), Rt)
        reach = np.isfinite(need)
        col = np.array([np.searchsorted(efs, e) if np.isfinite(e) else len(efs) - 1 for e in need])
        rec = test["recall"][np.arange(len(col)), col]
        r = contract_summary(rec, Rt)
        r.update(method="oracle", ef=float(np.mean(np.where(reach, need, efs[-1]))),
                 mean_ndis=float(test["ndis"][np.arange(len(col)), col].mean()),
                 mean_latency_us=float(np.nanmean(test["latency_us"][np.arange(len(col)), col])),
                 note=f"{(~reach).mean():.2%} of queries never reach target within grid")
        rows.append(r)
    cols = ["target", "method", "ef", "mean_recall", "p5_recall", "violation_rate", "mean_shortfall",
            "mean_ndis", "mean_latency_us", "note"]
    df = pd.DataFrame(rows)
    return df[[c for c in cols if c in df.columns]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--backend", choices=["faiss", "hnswlib"], default="faiss")
    ap.add_argument("--k", type=int, default=10, help="Recall@k (use 50 or 100 when any target is >= 0.95)")
    ap.add_argument("--efs", default=DEFAULT_EFS, help="comma-separated efSearch grid")
    ap.add_argument("--targets", default="0.80,0.90,0.95,0.99", help="declared recall targets Rt")
    ap.add_argument("--alpha", type=float, default=0.10, help="allowed violation rate for fixed_ef_alpha")
    ap.add_argument("--max-queries", type=int, default=0, help="cap queries per split (0 = all)")
    ap.add_argument("--eval-stream", default=None, help="evaluate on <dataset>/streams/<name> instead of test queries")
    ap.add_argument("--no-per-query", action="store_true", help="skip the single-query loop (no ndis/latency)")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=None, help="output dir (default results/<dataset>/<tag>[/<stream>])")
    args = ap.parse_args()

    efs = sorted(int(e) for e in args.efs.split(","))
    # HNSW search uses max(ef, k), so ef values below k would all repeat the ef=k search.
    dropped = [e for e in efs if e < args.k]
    efs = [e for e in efs if e >= args.k]
    if dropped:
        efs = sorted(set([args.k] + efs))
        log(f"efSearch values below k={args.k} would repeat the ef=k search; dropped {dropped}, grid is now {efs}")
    targets = [float(t) for t in args.targets.split(",")]
    ds = Dataset.load(args.dataset, args.root)
    params = HNSWParams(args.M, args.efc, args.backend)
    index = get_or_build(ds, params, log=log)

    out = args.out or os.path.join(results_root(), ds.name, params.tag(), args.eval_stream or "test")
    os.makedirs(out, exist_ok=True)
    cap = args.max_queries or None

    splits = {"train": (ds.queries("train")[:cap], ds.groundtruth("train")[0][:cap])}
    if args.eval_stream:
        s = ds.stream(args.eval_stream)
        splits["eval"] = (s["queries"][:cap], s["gt_I"][:cap])
    else:
        splits["eval"] = (ds.queries("test")[:cap], ds.groundtruth("test")[0][:cap])

    results, summary = {}, []
    for split, (q, gt) in splits.items():
        log(f"{split}: {len(q)} queries, sweeping {len(efs)} efSearch values")
        res = sweep(index, q, gt, args.k, efs, per_query=not args.no_per_query)
        results[split] = res
        np.savez_compressed(os.path.join(out, f"sweep_{split}.npz"), efs=np.array(efs), **res)
        for j, ef in enumerate(efs):
            summary.append({
                "split": split, "ef": ef, "k": args.k,
                "mean_recall": res["recall"][:, j].mean(),
                "p5_recall": np.percentile(res["recall"][:, j], 5),
                "mean_ndis": res["ndis"][:, j].mean(),
                "mean_latency_us": np.nanmean(res["latency_us"][:, j]),
                "batch_qps": res["qps"][j],
            })
    pd.DataFrame(summary).to_csv(os.path.join(out, "sweep_summary.csv"), index=False)

    if not args.no_per_query:
        df = contract_table(results["train"], results["eval"], efs, targets, args.alpha)
        df.to_csv(os.path.join(out, "contract.csv"), index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
            print("\nRecall-contract baselines on evaluation queries:\n")
            print(df.to_string(index=False))

    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(args), "efs": efs, "targets": targets, "index_build_seconds": index.build_seconds,
                   "dataset_meta": ds.meta}, f, indent=2)
    log(f"results written to {out}")


if __name__ == "__main__":
    main()
