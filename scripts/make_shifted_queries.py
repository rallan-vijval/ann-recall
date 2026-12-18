#!/usr/bin/env python
"""Build shifted query streams (scenarios S1-S3 from the proposal) with exact ground truth.

    python scripts/make_shifted_queries.py sift1m noise   --max-noise 0.3
    python scripts/make_shifted_queries.py sift1m topic   --clusters 20 --seen-frac 0.5
    python scripts/make_shifted_queries.py t2i1m  crossmodal

Each stream is written to $ANN_DATA_DIR/<dataset>/streams/<stream-name>/ with
    queries.npy, gt_I.npy, gt_D.npy   the stream, in arrival order
    labels.npy                        per-query label (noise level / cluster id / is_text)
    info.json                         how it was generated
and can be evaluated with:  python scripts/run_baseline.py <dataset> --eval-stream <stream-name>

Scenarios
---------
noise       S1: test queries in order, with Gaussian noise whose relative norm grows
            linearly from 0 to --max-noise along the stream.
topic       S3: k-means on the base vectors; clusters split into "seen" and "unseen".
            The stream starts with test queries from seen clusters and switches to
            unseen ones halfway (--switch). train_labels.npy marks which training
            queries are in seen clusters, so a predictor can be trained on seen only.
crossmodal  S2 (t2i1m only): mixes in-distribution image queries with text queries;
            the share of text queries rises linearly from 0 to 1.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import faiss  # noqa: E402

from annrecall.data import Dataset  # noqa: E402
from annrecall.groundtruth import exact_knn  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_stream(ds: Dataset, name: str, queries, labels, info: dict, k_gt: int, extra: dict | None = None):
    d = ds.stream_dir(name)
    os.makedirs(d, exist_ok=True)
    queries = np.ascontiguousarray(queries, dtype="float32")
    log(f"ground truth for stream '{name}' ({len(queries)} queries)")
    D, I = exact_knn(ds.base(), queries, k_gt, ds.metric, log=log)
    np.save(os.path.join(d, "queries.npy"), queries)
    np.save(os.path.join(d, "gt_I.npy"), I)
    np.save(os.path.join(d, "gt_D.npy"), D)
    np.save(os.path.join(d, "labels.npy"), np.asarray(labels))
    for k, v in (extra or {}).items():
        np.save(os.path.join(d, f"{k}.npy"), v)
    with open(os.path.join(d, "info.json"), "w") as f:
        json.dump(info, f, indent=2)
    log(f"wrote {d}")


def maybe_normalize(ds: Dataset, x: np.ndarray) -> np.ndarray:
    # GloVe was normalised for angular distance; keep shifted queries on the unit sphere.
    if ds.name.startswith("glove"):
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x


def make_noise(ds: Dataset, args):
    rng = np.random.default_rng(args.seed)
    q = ds.queries("test")[: args.n or None].astype("float32")
    n = len(q)
    levels = np.linspace(0.0, args.max_noise, n)
    g = rng.normal(size=q.shape).astype("float32")
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    noisy = q + (levels * np.linalg.norm(q, axis=1))[:, None] * g
    noisy = maybe_normalize(ds, noisy)
    name = args.name or f"noise_ramp_{args.max_noise:g}"
    save_stream(ds, name, noisy, levels.astype("float32"),
                {"scenario": "S1 noise", "max_noise": args.max_noise, "seed": args.seed}, args.k_gt)


def make_topic(ds: Dataset, args):
    rng = np.random.default_rng(args.seed)
    base = ds.base()
    sample = np.ascontiguousarray(base[rng.choice(len(base), size=min(len(base), 200_000), replace=False)], dtype="float32")
    log(f"k-means with {args.clusters} clusters on {len(sample)} base vectors")
    km = faiss.Kmeans(ds.dim, args.clusters, niter=25, seed=args.seed, spherical=ds.metric == "ip")
    km.train(sample)
    test = ds.queries("test").astype("float32")
    train = ds.queries("train").astype("float32")
    _, lt = km.index.search(test, 1)
    _, ltr = km.index.search(train, 1)
    lt, ltr = lt[:, 0], ltr[:, 0]
    perm = rng.permutation(args.clusters)
    seen = np.sort(perm[: int(round(args.seen_frac * args.clusters))])
    is_seen_test = np.isin(lt, seen)
    pre, post = np.where(is_seen_test)[0], np.where(~is_seen_test)[0]
    rng.shuffle(pre)
    rng.shuffle(post)
    n = min(args.n or len(test), 2 * min(len(pre), len(post)))
    n_pre = int(n * args.switch)
    order = np.concatenate([pre[:n_pre], post[: n - n_pre]])
    name = args.name or f"topic_shift_c{args.clusters}"
    save_stream(
        ds, name, test[order], lt[order],
        {"scenario": "S3 topic drift", "clusters": args.clusters, "seen_clusters": seen.tolist(),
         "switch_at": n_pre, "seed": args.seed,
         "note": "train a predictor only on train queries with train_seen==True"},
        args.k_gt,
        extra={"train_labels": ltr, "train_seen": np.isin(ltr, seen), "centroids": km.centroids},
    )


def make_crossmodal(ds: Dataset, args):
    if "image_queries" not in ds.list_streams():
        sys.exit("crossmodal needs the t2i1m dataset (it has an image_queries stream)")
    rng = np.random.default_rng(args.seed)
    img = ds.stream("image_queries")["queries"]
    txt = ds.queries("test")
    n = min(args.n or 10_000, len(img), len(txt))
    p_text = np.linspace(0.0, 1.0, n)
    is_text = rng.random(n) < p_text
    q = np.where(is_text[:, None], txt[:n], img[:n])
    name = args.name or "crossmodal_ramp"
    save_stream(ds, name, q, is_text.astype("int8"),
                {"scenario": "S2 cross-modal", "seed": args.seed, "label": "1 = text query, 0 = image query"}, args.k_gt)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("scenario", choices=["noise", "topic", "crossmodal"])
    ap.add_argument("--name", default=None, help="stream name (default derived from scenario)")
    ap.add_argument("--n", type=int, default=0, help="stream length (0 = all available test queries)")
    ap.add_argument("--max-noise", type=float, default=0.3)
    ap.add_argument("--clusters", type=int, default=20)
    ap.add_argument("--seen-frac", type=float, default=0.5)
    ap.add_argument("--switch", type=float, default=0.5, help="fraction of stream before the topic switch")
    ap.add_argument("--k-gt", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    ds = Dataset.load(args.dataset, args.root)
    {"noise": make_noise, "topic": make_topic, "crossmodal": make_crossmodal}[args.scenario](ds, args)


if __name__ == "__main__":
    main()
