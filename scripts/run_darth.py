#!/usr/bin/env python
"""Evaluate DARTH early termination (plus plain-HNSW and oracle references) on a query set.

    python scripts/run_darth.py sift1m --model k50_ef1024
    python scripts/run_darth.py sift1m --model k50_ef1024 --eval-stream noise_ramp_0.3
    python scripts/run_darth.py sift1m --model k50_ef1024_seen-topic_shift_c20 --eval-stream topic_shift_c20

For every evaluation query it runs, with the model's k and efSearch:
  plain   full HNSW search, no early stop (the cost DARTH's speedups are measured against)
  oracle  stops the first time the TRUE recall reaches Rt (a perfect recall predictor)
  darth   stops when the PREDICTED recall reaches Rt + delta (delta = 0: plain DARTH)
for every target Rt in --targets and every margin in --deltas.

Outputs in results/<dataset>/<index-tag>/<split>/darth/<model>/:
  summary.csv     one row per (method, target, delta): mean recall, violation rate (share of
                  queries with recall < Rt), p5 recall, mean distance computations, speedup
                  over plain, early-stop rate, mean predictor calls
  perquery.npz    per-query recall / ndis / stopped / predicted recall, in stream order, so
                  windowed violation rates along a shifted stream can be plotted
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

from annrecall import darth  # noqa: E402
from annrecall.data import Dataset, results_root  # noqa: E402
from annrecall.graph import HNSWGraph  # noqa: E402
from annrecall.hnsw import HNSWParams  # noqa: E402
from annrecall.metrics import contract_summary  # noqa: E402
from annrecall.parallel import chunks, default_workers, parallel_map  # noqa: E402
from build_index import get_or_build  # noqa: E402

G: dict = {}  # shared with forked workers


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _init_worker(model_path: str) -> None:
    G["booster"], _ = darth.load_model(model_path)


def _key(method: str, target: float | None = None, delta: float | None = None) -> str:
    if target is None:
        return method
    return f"{method}_t{target:.2f}" + (f"_d{delta:+.3f}" if delta is not None else "")


def _work(idx: range):
    g, Q, GT, a, meta = G["graph"], G["Q"], G["GT"], G["args"], G["meta"]
    k, ef = meta["k"], meta["ef"]
    out: dict[str, dict[str, list]] = {}

    def rec(key, **vals):
        d = out.setdefault(key, {})
        for name, v in vals.items():
            d.setdefault(name, []).append(v)

    for i in idx:
        q, gt = Q[i], GT[i]
        if "plain" in a.methods:
            _, _, st, _ = g.search(q, k, ef, gt=gt)
            rec("plain", recall=st.recall(), ndis=st.ndis, nstep=st.nstep)
        for t in a.targets:
            if "oracle" in a.methods:
                _, _, st, stopped = g.search(q, k, ef, stop=darth.OracleStopper(t), gt=gt)
                rec(_key("oracle", t), recall=st.recall(), ndis=st.ndis, stopped=stopped)
            if "darth" in a.methods:
                for dlt in a.deltas:
                    goal = min(t + dlt, 1.0)
                    dist = darth.dists_for_target(G["first"], G["fnd"], goal)
                    stopper = darth.DarthStopper(G["booster"], t, ipi=dist / 2, mpi=dist / 10, delta=dlt)
                    _, _, st, stopped = g.search(q, k, ef, stop=stopper, gt=gt)
                    rec(_key("darth", t, dlt), recall=st.recall(), ndis=st.ndis, stopped=stopped,
                        pred=stopper.last_pred, calls=stopper.calls)
    return {key: {n: np.asarray(v) for n, v in d.items()} for key, d in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--model", default="k50_ef1024", help="model tag from train_darth.py")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--targets", default="0.80,0.90,0.95,0.99")
    ap.add_argument("--deltas", default="0", help="comma-separated safety margins for DARTH (0 = plain DARTH)")
    ap.add_argument("--methods", default="plain,oracle,darth")
    ap.add_argument("--eval-stream", default=None, help="evaluate on <dataset>/streams/<name> instead of test queries")
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    args.targets = [float(t) for t in args.targets.split(",")]
    args.deltas = [float(d) for d in args.deltas.split(",")]
    args.methods = [m.strip() for m in args.methods.split(",")]

    ds = Dataset.load(args.dataset, args.root)
    params = HNSWParams(args.M, args.efc, "faiss")
    res_dir = os.path.join(results_root(), ds.name, params.tag())
    mpath = darth.model_dir(res_dir, args.model)
    with open(os.path.join(mpath, "meta.json")) as f:
        meta = json.load(f)
    logs = np.load(os.path.join(mpath, "train_logs.npz"))
    log(f"model {args.model}: k={meta['k']} ef={meta['ef']}, trained on {meta['n_train_queries']} queries, "
        f"held-out R^2 {meta['validation']['r2']:.3f}")

    index = get_or_build(ds, params, log=log)
    graph = HNSWGraph(index.index, ds.base(mmap=False), ds.metric)
    split = args.eval_stream or "test"
    if args.eval_stream:
        s = ds.stream(args.eval_stream)
        Q, GT = s["queries"], s["gt_I"]
    else:
        Q, GT = ds.queries("test"), ds.groundtruth("test")[0]
    if args.max_queries:
        Q, GT = Q[: args.max_queries], GT[: args.max_queries]
    Q = np.ascontiguousarray(Q, dtype="float32")

    G.update(graph=graph, Q=Q, GT=GT, args=args, meta=meta, first=logs["first_ndis"], fnd=logs["final_ndis"])
    log(f"{split}: {len(Q)} queries, methods {args.methods}, targets {args.targets}, deltas {args.deltas}, "
        f"{args.workers} workers")
    t0 = time.time()
    parts = parallel_map(_work, chunks(len(Q), args.workers * 4), args.workers,
                         initializer=_init_worker, initargs=(mpath,))
    log(f"  done in {time.time() - t0:.0f}s")
    keys = parts[0].keys()
    merged = {key: {n: np.concatenate([p[key][n] for p in parts]) for n in parts[0][key]} for key in keys}

    out = os.path.join(res_dir, split, "darth", args.model)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "perquery.npz"),
                        **{f"{key}__{n}": v for key, d in merged.items() for n, v in d.items()})

    plain_ndis = merged["plain"]["ndis"].mean() if "plain" in merged else np.nan
    rows = []
    if "plain" in merged:
        for t in args.targets:
            r = contract_summary(merged["plain"]["recall"], t)
            r.update(method="plain", delta=np.nan, mean_ndis=plain_ndis, speedup=1.0, early_stop_rate=0.0)
            rows.append(r)
    for t in args.targets:
        for method, dlts in (("oracle", [None]), ("darth", args.deltas)):
            for dlt in dlts:
                key = _key(method, t, dlt)
                if key not in merged:
                    continue
                d = merged[key]
                r = contract_summary(d["recall"], t)
                r.update(method=method, delta=np.nan if dlt is None else dlt, mean_ndis=d["ndis"].mean(),
                         speedup=plain_ndis / d["ndis"].mean(), early_stop_rate=d["stopped"].mean())
                if "calls" in d:
                    r["mean_calls"] = d["calls"].mean()
                rows.append(r)
    df = pd.DataFrame(rows)
    cols = ["target", "method", "delta", "mean_recall", "p5_recall", "violation_rate", "mean_shortfall",
            "mean_ndis", "speedup", "early_stop_rate", "mean_calls"]
    df = df[[c for c in cols if c in df.columns]].sort_values(["target", "method"], kind="stable")
    df.to_csv(os.path.join(out, "summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print("\nDARTH vs references (speedup = plain mean ndis / method mean ndis):\n")
        print(df.to_string(index=False))
        contract = os.path.join(res_dir, split, "contract.csv")
        if os.path.exists(contract):
            c = pd.read_csv(contract)
            c = c[c["method"].isin(["fixed_ef_mean", "fixed_ef_alpha"]) & c["target"].isin(args.targets)]
            if len(c):
                print("\nFixed-efSearch baselines on the same queries (from run_baseline.py, contract.csv):\n")
                print(c[["target", "method", "ef", "mean_recall", "violation_rate", "mean_ndis"]].to_string(index=False))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(args), "split": split, "model_meta": meta}, f, indent=2, default=str)
    log(f"results written to {out}")


if __name__ == "__main__":
    main()
