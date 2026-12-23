#!/usr/bin/env python
"""RQ2/RQ3: the audited adaptive margin (adaptive conformal inference) on top of DARTH.

    python scripts/run_controller.py sift1m --model k50_ef1024                       # test queries
    python scripts/run_controller.py sift1m --model k50_ef1024 --eval-stream noise_ramp_0.3
    python scripts/run_controller.py sift1m --model k50_ef1024_seen-topic_shift_c20 --eval-stream topic_shift_c20

Every method stops a search when DARTH's predicted recall p satisfies
    1 - p  <=  (1 - Rt) * exp(-delta)            (margin on the shortfall scale)
and differs only in how the margin delta is chosen:

  darth    delta = 0 always (DARTH as published)
  static   delta fixed once: the smallest value on a grid whose violation rate on held-out
           training queries is <= alpha (a one-off split-conformal calibration)
  aci      starts from the static delta and keeps adjusting it while the stream runs.
           Each query is audited with probability --audit-rates: in the background we run
           a full search (efSearch = the model's ef, recall about 0.9995) as the answer key,
           measure the served answer's recall r against it, and update
               delta <- clip(delta + gamma * (1[r < Rt] - alpha), delta_min, delta_max)
           (Gibbs & Candes 2021). Violations push delta up (stricter), passes pull it down.
  aci_cold same as aci but starting from delta = 0 (only with --cold)

The served answers are always scored against the exact ground truth, so the reported
violation rate is the true one; the controller itself only ever sees its audits.

Costs (distance computations per query): `search_ndis` is the served search; `audit_ndis` is
the audit searches averaged over all queries; `total_ndis` is their sum. The brute-force
audit alternative would cost n_base distance computations per audit (column
`audit_ndis_bruteforce`).

Outputs in results/<dataset>/<index-tag>/<split>/controller/<model>/:
  summary.csv         one row per (target, alpha, method, audit rate, gamma, seed); for streams with
                      a two-valued label (S2: 1 = text, 0 = image query) also viol_label0/1
  summary_mean.csv    averaged over seeds
  perquery.npz        per-query recall, ndis, delta and audit flags for every run
  controller_*.png    windowed violation rate and delta along the stream (seed 0)
The static calibration is cached in the model directory (static_calibration.csv).
"""

from __future__ import annotations

import argparse
import itertools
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
from annrecall.parallel import chunks, default_workers, parallel_map  # noqa: E402
from build_index import get_or_build  # noqa: E402

G: dict = {}  # shared with forked workers
DELTA_GRID = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _init_worker(model_path: str) -> None:
    G["booster"], _ = darth.load_model(model_path)


def _darth_search(q, gt, target, delta):
    goal = darth.shortfall_goal(target, delta)
    dist = darth.dists_for_target(G["first"], G["fnd"], goal)
    stopper = darth.DarthStopper(G["booster"], target, ipi=dist / 2, mpi=dist / 10, goal=goal)
    ids, _, st, _ = G["graph"].search(q, G["k"], G["ef"], stop=stopper, gt=gt)
    return ids, st


# --------------------------------------------------------------------------- workers
def _plain(idx: range):
    """Search without early stop at efSearch G["ef_full"] (audit answer key / plain reference)."""
    ids, nd, rec = [], [], []
    for i in idx:
        a, _, st, _ = G["graph"].search(G["Q"][i], G["k"], G["ef_full"], gt=G["GT"][i])
        ids.append(a), nd.append(st.ndis), rec.append(st.recall())
    return np.stack(ids), np.array(nd), np.array(rec)


def _calib(job):
    """Violation rate and cost of a fixed delta on the calibration queries."""
    target, delta = job
    rec, nd = [], []
    for q, gt in zip(G["Qc"], G["GTc"]):
        _, st = _darth_search(q, gt, target, delta)
        rec.append(st.recall()), nd.append(st.ndis)
    rec = np.array(rec)
    return {"target": target, "delta": delta, "violation_rate": float((rec < target - 1e-12).mean()),
            "mean_recall": float(rec.mean()), "mean_ndis": float(np.mean(nd))}


def _run(cfg: dict):
    """One pass over the stream with one margin policy. Sequential: delta depends on history."""
    Q, GT, k = G["Q"], G["GT"], G["k"]
    n = len(Q)
    # Audit coin flips get their own random stream. Seeding with the bare seed (0, 1, 2) would
    # reproduce the exact uniforms make_shifted_queries.py used to build the stream (also seed 0):
    # on crossmodal_ramp, seed 0 then audited almost only text queries.
    rng = np.random.default_rng([cfg["seed"], 7919])
    delta = cfg["delta0"]
    rec = np.empty(n, dtype="float32")
    nd = np.empty(n, dtype="int32")
    dl = np.empty(n, dtype="float32")
    aud = np.zeros(n, dtype=bool)
    for i in range(n):
        ids, st = _darth_search(Q[i], GT[i], cfg["target"], delta)
        rec[i], nd[i], dl[i] = st.recall(), st.ndis, delta
        if cfg["rate"] > 0 and rng.random() < cfg["rate"]:
            aud[i] = True
            r_audit = len(np.intersect1d(ids, G["plain_ids"][i])) / k
            err = 1.0 if r_audit < cfg["target"] - 1e-12 else 0.0
            delta = float(np.clip(delta + cfg["gamma"] * (err - cfg["alpha"]), cfg["dmin"], cfg["dmax"]))
    return cfg, rec, nd, dl, aud


# --------------------------------------------------------------------------- metrics
def rolling_violation(rec: np.ndarray, target: float, w: int) -> np.ndarray:
    v = (rec < target - 1e-12).astype("float64")
    c = np.concatenate([[0.0], np.cumsum(v)])
    return (c[w:] - c[:-w]) / w          # entry j = violation rate of queries j .. j+w-1


def recovery_queries(rec, target, alpha, start, w, tol):
    """Queries after `start` until the sliding-window violation rate first drops to <= alpha + tol.

    0 if it never rises above that after the shift; NaN if it never comes back down.
    """
    rv = rolling_violation(rec, target, w)
    after = rv[start:] if start < len(rv) else np.array([])
    if len(after) == 0:
        return np.nan
    ok = np.where(after <= alpha + tol)[0]
    if len(ok) == 0:
        return np.nan
    return float(ok[0] + w) if ok[0] > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--model", default="k50_ef1024")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--eval-stream", default=None)
    ap.add_argument("--targets", default="0.90,0.95,0.99")
    ap.add_argument("--alphas", default="0.05,0.10", help="allowed violation rates")
    ap.add_argument("--audit-rates", default="0.01,0.05,0.10")
    ap.add_argument("--gamma", type=float, default=0.1,
                    help="ACI step size (non-default values go to controller/<model>_gamma<g>)")
    ap.add_argument("--seeds", type=int, default=3, help="repeats with different audit samples")
    ap.add_argument("--delta-min", type=float, default=-2.0)
    ap.add_argument("--delta-max", type=float, default=5.0)
    ap.add_argument("--cold", action="store_true", help="also run ACI starting from delta = 0")
    ap.add_argument("--audit-ef", type=int, default=0,
                    help="efSearch of the audit search (default: the model's ef). A smaller value is a "
                         "cheaper but noisier answer key; results then go to controller/<model>_auditef<N>")
    ap.add_argument("--audit-exact", action="store_true",
                    help="audit against the stored exact ground truth (an ideal, brute-force answer key; "
                         "audit cost counted as n_base distance computations). Results go to "
                         "controller/<model>_auditexact")
    ap.add_argument("--tag", default="", help="suffix for the output folder, to keep runs with other "
                    "settings apart: controller/<model>[...]_<tag>")
    ap.add_argument("--window", type=int, default=500, help="window for recovery time and plots")
    ap.add_argument("--recovery-tol", type=float, default=0.02)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    targets = [float(x) for x in args.targets.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]
    rates = [float(x) for x in args.audit_rates.split(",")]

    ds = Dataset.load(args.dataset, args.root)
    params = HNSWParams(args.M, args.efc, "faiss")
    res_dir = os.path.join(results_root(), ds.name, params.tag())
    mpath = darth.model_dir(res_dir, args.model)
    with open(os.path.join(mpath, "meta.json")) as f:
        meta = json.load(f)
    logs = np.load(os.path.join(mpath, "train_logs.npz"))
    index = get_or_build(ds, params, log=log)
    graph = HNSWGraph(index.index, ds.base(mmap=False), ds.metric)
    G.update(graph=graph, k=meta["k"], ef=meta["ef"], first=logs["first_ndis"], fnd=logs["final_ndis"])
    log(f"model {args.model}: k={meta['k']} ef={meta['ef']}, held-out R^2 {meta['validation']['r2']:.3f}")

    # ---- static calibration on the training queries held out from model fitting
    if "val_query_ids" in logs.files:
        cal_ids = logs["val_query_ids"]
    else:  # models trained before val ids were saved: reproduce train_darth.py's split (seed 0)
        sel = logs["train_query_ids"]
        cal_ids = sel[np.random.default_rng(0).choice(len(sel), size=max(1, len(sel) // 10), replace=False)]
    cal_path = os.path.join(mpath, "static_calibration.csv")
    cal = pd.read_csv(cal_path) if os.path.exists(cal_path) else pd.DataFrame(columns=["target", "delta"])
    todo = [(t, d) for t in targets for d in DELTA_GRID
            if not ((np.isclose(cal["target"], t)) & (np.isclose(cal["delta"], d))).any()]
    if todo:
        src = meta.get("train_source", "train")
        if src.startswith("stream:"):
            st = ds.stream(src.split(":", 1)[1])
            Qsrc, GTsrc = st["queries"], st["gt_I"]
        else:
            Qsrc, GTsrc = ds.queries("train"), ds.groundtruth("train")[0]
        G.update(Qc=np.ascontiguousarray(Qsrc[cal_ids], dtype="float32"), GTc=GTsrc[cal_ids])
        log(f"static calibration: {len(cal_ids)} held-out training queries x {len(todo)} (target, delta) pairs")
        new = parallel_map(_calib, todo, args.workers, initializer=_init_worker, initargs=(mpath,))
        cal = pd.concat([cal, pd.DataFrame(new)], ignore_index=True).sort_values(["target", "delta"])
        cal.to_csv(cal_path, index=False)
    static = {}
    for t in targets:
        for a in alphas:
            c = cal[np.isclose(cal["target"], t) & (cal["violation_rate"] <= a)]
            static[(t, a)] = float(c["delta"].min()) if len(c) else float(max(DELTA_GRID))
            log(f"  static delta for Rt={t:.2f}, alpha={a:.2f}: {static[(t, a)]:+.2f}")

    # ---- evaluation stream
    split = args.eval_stream or "test"
    labels = None
    if args.eval_stream:
        s = ds.stream(args.eval_stream)
        Q, GT = s["queries"], s["gt_I"]
        if "labels" in s and len(np.unique(s["labels"])) == 2:   # e.g. S2: 1 = text, 0 = image query
            labels = s["labels"]
        with open(os.path.join(ds.stream_dir(args.eval_stream), "info.json")) as f:
            info = json.load(f)
    else:
        Q, GT, info = ds.queries("test"), ds.groundtruth("test")[0], {}
    if args.max_queries:
        Q, GT = Q[: args.max_queries], GT[: args.max_queries]
        labels = labels[: args.max_queries] if labels is not None else None
    Q = np.ascontiguousarray(Q, dtype="float32")
    n = len(Q)
    G.update(Q=Q, GT=GT)
    audit_ef = args.audit_ef or meta["ef"]

    def full_searches(ef_full):
        G["ef_full"] = ef_full
        parts = parallel_map(_plain, chunks(n, args.workers * 4), args.workers,
                             initializer=_init_worker, initargs=(mpath,))
        return tuple(np.concatenate([p[j] for p in parts]) for j in range(3))

    log(f"{split}: {n} queries; full searches (ef={meta['ef']}) for the plain reference and audit key")
    plain_ids, plain_nd, plain_rec = full_searches(meta["ef"])
    log(f"  plain: mean ndis {plain_nd.mean():.0f}, mean recall {plain_rec.mean():.4f}")
    if args.audit_exact:
        audit_ids = np.ascontiguousarray(GT[:, : meta["k"]])
        audit_nd = np.full(n, int(ds.meta["n_base"]), dtype="int64")
        audit_rec = np.ones(n)
        log(f"  audit answer key: exact ground truth (cost counted as {ds.meta['n_base']:,} per audit)")
    elif audit_ef == meta["ef"]:
        audit_ids, audit_nd, audit_rec = plain_ids, plain_nd, plain_rec
    else:
        audit_ids, audit_nd, audit_rec = full_searches(audit_ef)
        log(f"  audit answer key (ef={audit_ef}): mean ndis {audit_nd.mean():.0f}, "
            f"recall vs exact {audit_rec.mean():.4f}")
    G["plain_ids"] = audit_ids

    # ---- runs
    base = dict(gamma=args.gamma, dmin=args.delta_min, dmax=args.delta_max)
    cfgs = []
    for t, a in itertools.product(targets, alphas):
        cfgs.append(dict(base, method="darth", target=t, alpha=a, rate=0.0, seed=0, delta0=0.0))
        cfgs.append(dict(base, method="static", target=t, alpha=a, rate=0.0, seed=0, delta0=static[(t, a)]))
        for r, sd in itertools.product(rates, range(args.seeds)):
            cfgs.append(dict(base, method="aci", target=t, alpha=a, rate=r, seed=sd, delta0=static[(t, a)]))
            if args.cold:
                cfgs.append(dict(base, method="aci_cold", target=t, alpha=a, rate=r, seed=sd, delta0=0.0))
    log(f"{len(cfgs)} runs over the stream on {args.workers} workers")
    t0 = time.time()
    runs = parallel_map(_run, cfgs, args.workers, initializer=_init_worker, initargs=(mpath,))
    log(f"  done in {time.time() - t0:.0f}s")

    # ---- summaries
    switch = int(info.get("switch_at", n // 2))
    half_name = "after switch" if "switch_at" in info else "2nd half"
    rows, arrays = [], {}
    for cfg, rec, nd, dl, aud in runs:
        t, a = cfg["target"], cfg["alpha"]
        viol = rec < t - 1e-12
        audit_cost = audit_nd[aud].sum() / n
        name = f"{cfg['method']}_t{t:.2f}_a{a:.2f}_r{cfg['rate']:.3f}_s{cfg['seed']}"
        arrays.update({f"{name}__recall": rec, f"{name}__ndis": nd, f"{name}__delta": dl, f"{name}__audited": aud})
        rows.append({
            "target": t, "alpha": a, "method": cfg["method"], "audit_rate": cfg["rate"], "gamma": cfg["gamma"],
            "seed": cfg["seed"], "delta0": cfg["delta0"], "delta_final": float(dl[-1]), "delta_mean": float(dl.mean()),
            "violation_rate": float(viol.mean()),
            "viol_1st_half" if "switch_at" not in info else "viol_before_switch": float(viol[:switch].mean()),
            f"viol_{half_name.replace(' ', '_')}": float(viol[switch:].mean()),
            "viol_last_fifth": float(viol[-n // 5:].mean()),
            **({f"viol_label{int(v)}": float(viol[labels == v].mean()) for v in np.unique(labels)}
               if labels is not None else {}),
            "mean_recall": float(rec.mean()), "p5_recall": float(np.percentile(rec, 5)),
            "search_ndis": float(nd.mean()), "audit_ndis": float(audit_cost),
            "total_ndis": float(nd.mean() + audit_cost),
            "speedup_vs_plain": float(plain_nd.mean() / (nd.mean() + audit_cost)),
            "audits": int(aud.sum()), "audit_ndis_bruteforce": float(aud.sum() * ds.meta["n_base"] / n),
            "recovery_queries": recovery_queries(rec, t, a, switch, args.window, args.recovery_tol)
            if "switch_at" in info else np.nan,
        })
    df = pd.DataFrame(rows)
    out = os.path.join(res_dir, split, "controller",
                       args.model + ("_auditexact" if args.audit_exact
                                     else f"_auditef{audit_ef}" if audit_ef != meta["ef"] else "")
                       + (f"_gamma{args.gamma:g}" if args.gamma != 0.1 else "")
                       + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "summary.csv"), index=False)
    np.savez_compressed(os.path.join(out, "perquery.npz"), plain_ndis=plain_nd, plain_recall=plain_rec,
                        audit_ndis=audit_nd, audit_key_recall=audit_rec, **arrays)
    keys = ["target", "alpha", "method", "audit_rate"]
    mean = df.drop(columns=["seed", "gamma"]).groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    mean.to_csv(os.path.join(out, "summary_mean.csv"), index=False)
    show = [c for c in ["target", "alpha", "method", "audit_rate", "violation_rate", "viol_before_switch",
                        "viol_after_switch", "viol_1st_half", "viol_2nd_half", "viol_last_fifth",
                        "viol_label0", "viol_label1", "search_ndis",
                        "audit_ndis", "total_ndis", "speedup_vs_plain", "delta_final", "recovery_queries"]
            if c in mean.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(f"\n{split}: controller results (mean over {args.seeds} audit seeds; plain ndis {plain_nd.mean():.0f})\n")
        print(mean[show].to_string(index=False))

    # ---- plots: windowed violation rate and delta along the stream, seed 0
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = args.window
    for a in alphas:
        fig, axes = plt.subplots(2, len(targets), figsize=(4.4 * len(targets), 5.6), squeeze=False, sharex=True)
        for j, t in enumerate(targets):
            for cfg, rec, nd, dl, aud in runs:
                if cfg["target"] != t or cfg["alpha"] != a or cfg["seed"] != 0:
                    continue
                lab = cfg["method"] + (f" {cfg['rate']:.0%}" if cfg["rate"] else "")
                rv = rolling_violation(rec, t, w)
                x = np.arange(len(rv)) + w
                axes[0][j].plot(x, rv, lw=1.2, label=lab)
                axes[1][j].plot(np.arange(n), dl, lw=1.2, label=lab)
            axes[0][j].axhline(a, color="k", ls=":", lw=1)
            if "switch_at" in info:
                for ax in axes[:, j]:
                    ax.axvline(switch, color="grey", ls="--", lw=1)
            axes[0][j].set_title(f"Rt = {t:.2f}, alpha = {a:.2f}")
            axes[0][j].set_ylim(0, max(0.5, a * 3))
            axes[1][j].set_xlabel("query position in stream")
        axes[0][0].set_ylabel(f"violation rate (last {w})")
        axes[1][0].set_ylabel("margin delta")
        axes[0][-1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"controller_alpha{a:.2f}.png"), dpi=130)
        plt.close(fig)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(args), "split": split, "audit_ef": "exact" if args.audit_exact else audit_ef, "static_delta": {f"{t}_{a}": v for (t, a), v in static.items()},
                   "model_meta": meta}, f, indent=2, default=str)
    log(f"results written to {out}")


if __name__ == "__main__":
    main()
