#!/usr/bin/env python
"""Violation rate along a shifted query stream (RQ1 view), from run_darth.py output.

    python scripts/stream_report.py sift1m topic_shift_c20 --model k50_ef1024_seen-topic_shift_c20
    python scripts/stream_report.py sift1m noise_ramp_0.3  --model k50_ef1024 --window 1000

Prints the violation rate (share of queries with recall < Rt) in consecutive segments of
the stream for each method and target, and saves a plot of the windowed violation rate.
For topic-shift streams the segments are "before switch" / "after switch"; for other
streams they are --segments equal parts (e.g. low noise ... high noise).

Output: results/<dataset>/<index-tag>/<stream>/darth/<model>/stream_report.{csv,png}
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from annrecall.data import Dataset, results_root  # noqa: E402
from annrecall.hnsw import HNSWParams  # noqa: E402
from annrecall.metrics import windowed_violation_rate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("stream")
    ap.add_argument("--model", default="k50_ef1024")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--segments", type=int, default=5, help="equal segments for non-topic streams")
    ap.add_argument("--window", type=int, default=500, help="window size for the plot")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    ds = Dataset.load(args.dataset, args.root)
    d = os.path.join(results_root(), ds.name, HNSWParams(args.M, args.efc, "faiss").tag(), args.stream,
                     "darth", args.model)
    pq = np.load(os.path.join(d, "perquery.npz"))
    with open(os.path.join(ds.stream_dir(args.stream), "info.json")) as f:
        info = json.load(f)
    keys = sorted({k.split("__")[0] for k in pq.files if k.endswith("__recall")})
    n = len(pq[keys[0] + "__recall"])

    if "switch_at" in info:
        sw = int(info["switch_at"])
        segs = [("before switch", 0, sw), ("after switch", sw, n)]
    else:
        b = np.linspace(0, n, args.segments + 1).astype(int)
        segs = [(f"part {i + 1}/{args.segments}", b[i], b[i + 1]) for i in range(args.segments)]

    rows = []
    for key in keys:
        if key == "plain":
            continue
        target = float(key.split("_t")[1][:4])
        rec, nd = pq[key + "__recall"], pq[key + "__ndis"]
        row = {"series": key, "target": target}
        for name, a, b_ in segs:
            row[f"viol {name}"] = float((rec[a:b_] < target - 1e-12).mean())
            row[f"ndis {name}"] = float(nd[a:b_].mean())
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["target", "series"])
    df.to_csv(os.path.join(d, "stream_report.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(f"\n{args.stream} ({n} queries, scenario: {info.get('scenario', '?')})\n")
        print(df.to_string(index=False))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = sorted({r["target"] for r in rows})
    fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 3.2), squeeze=False)
    for ax, t in zip(axes[0], targets):
        for key in keys:
            if key == "plain" or abs(float(key.split("_t")[1][:4]) - t) > 1e-9:
                continue
            w = windowed_violation_rate(pq[key + "__recall"], t, args.window)
            ax.plot((np.arange(len(w)) + 0.5) * args.window, w, label=key.split("_t")[0] + key.split("_t")[1][4:])
        if "switch_at" in info:
            ax.axvline(info["switch_at"], color="grey", ls="--", lw=1)
        ax.set_title(f"Rt = {t:.2f}")
        ax.set_xlabel("query position in stream")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel(f"violation rate (window {args.window})")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "stream_report.png"), dpi=130)
    print(f"\nwritten {os.path.join(d, 'stream_report.csv')} and stream_report.png")


if __name__ == "__main__":
    main()
