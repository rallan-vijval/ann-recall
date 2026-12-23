#!/usr/bin/env python
"""Download benchmark datasets and convert them to the standard layout (see annrecall/data.py).

Examples
--------
    python scripts/download_data.py --list
    python scripts/download_data.py synthetic          # no network, a few seconds
    python scripts/download_data.py sift1m glove100    # ~0.5 GB + ~0.5 GB
    python scripts/download_data.py t2i1m              # ~0.9 GB download (cropped)
    python scripts/download_data.py yfcc10m-filtered   # ~2.5 GB, raw files only for now

Data goes to $ANN_DATA_DIR (default: newest /scratch/scratch-space/expires-*/$USER/ann-recall).
Raw downloads are kept in <dataset>/raw/ so re-running only redoes the conversion.

Train queries
-------------
DARTH-style predictors and fixed-ef tuning need queries that are *not* the test
queries. SIFT1M and GloVe from ann-benchmarks ship only test queries, so we hold
out --n-train random base vectors as training queries and remove them from the
indexed base (so 1,000,000 -> 990,000 for SIFT with the default 10k).
Text-to-Image uses its official text "learn" queries instead.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from annrecall.data import Dataset, data_root, make_synthetic, scratch_expiry, write_dataset  # noqa: E402
from annrecall.io import fix_cropped_xbin_header, xbin_mmap  # noqa: E402

ANN_BENCHMARKS = "http://ann-benchmarks.com/"
T2I_URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/"
YFCC_URL = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/"

DATASETS = {
    "synthetic": "20k x 32-d Gaussian mixture, generated locally (smoke tests)",
    "sift1m": "SIFT1M, 128-d, L2 (ann-benchmarks HDF5, ~500 MB)",
    "glove100": "GloVe-100, 1.18M x 100-d, angular -> normalised + inner product (~460 MB)",
    "t2i1m": "Yandex Text-to-Image, first 1M image vectors, 200-d, IP; text queries (~900 MB)",
    "yfcc10m-filtered": "Big-ANN'23 filtered track (YFCC 10M, 192-d uint8 + tags). Raw download only.",
}


# --------------------------------------------------------------------------- helpers
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url: str, dst: str, max_bytes: int | None = None) -> str:
    """Download url -> dst (atomic via .part). If max_bytes, fetch only the first max_bytes (HTTP Range)."""
    if os.path.exists(dst):
        log(f"  already have {os.path.basename(dst)}")
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "ann-recall-downloader"})
    if max_bytes is not None:
        req.add_header("Range", f"bytes=0-{max_bytes - 1}")
    log(f"  downloading {url}" + (f" (first {max_bytes / 2**20:.0f} MiB)" if max_bytes else ""))
    t0 = time.time()
    got = 0
    last = 0.0
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while True:
            block = r.read(1 << 22)
            if not block:
                break
            if max_bytes is not None and got + len(block) > max_bytes:
                block = block[: max_bytes - got]
            f.write(block)
            got += len(block)
            if time.time() - last > 15:
                last = time.time()
                pct = f"{100 * got / total:.0f}%" if total else "?"
                log(f"    {got / 2**20:.0f} MiB ({pct}) at {got / 2**20 / (time.time() - t0 + 1e-9):.1f} MiB/s")
            if max_bytes is not None and got >= max_bytes:
                break
    if max_bytes is not None and got < max_bytes:
        raise IOError(f"short download of {url}: got {got} of {max_bytes} bytes")
    os.replace(tmp, dst)
    log(f"  done: {got / 2**20:.0f} MiB in {time.time() - t0:.0f}s")
    return dst


def holdout_split(base: np.ndarray, n_train: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(base))
    train_idx = np.sort(idx[:n_train])
    keep = np.ones(len(base), dtype=bool)
    keep[train_idx] = False
    return np.ascontiguousarray(base[keep]), np.ascontiguousarray(base[train_idx])


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


# --------------------------------------------------------------------------- datasets
def prep_synthetic(out: str, args) -> None:
    base, q, qt = make_synthetic(seed=args.seed)
    write_dataset(out, "synthetic", "l2", base, q, qt, k_gt=args.k_gt, log=log, extra_meta={"source": "synthetic"})


def prep_ann_benchmarks(out: str, args, hdf5_name: str, name: str, angular: bool) -> None:
    import h5py

    raw = download(ANN_BENCHMARKS + hdf5_name, os.path.join(out, "raw", hdf5_name))
    with h5py.File(raw, "r") as f:
        base = np.asarray(f["train"], dtype="float32")
        queries = np.asarray(f["test"], dtype="float32")
    if args.n_test:
        queries = queries[: args.n_test]
    metric = "l2"
    if angular:
        base, queries, metric = normalize(base), normalize(queries), "ip"
    base, train_q = holdout_split(base, args.n_train, args.seed)
    log(f"  base {base.shape}, test queries {queries.shape}, held-out train queries {train_q.shape}")
    write_dataset(
        out, name, metric, base, queries, train_q, k_gt=args.k_gt, log=log,
        extra_meta={"source": ANN_BENCHMARKS + hdf5_name, "train_queries": f"{args.n_train} base vectors held out (seed {args.seed})"},
    )


def prep_t2i(out: str, args) -> None:
    d = 200
    n_base = 1_000_000
    n_img = args.n_image_queries
    rawdir = os.path.join(out, "raw")
    # base: first n_base + n_img image vectors of the 1B file (Range request), header rewritten
    base_fn = os.path.join(rawdir, f"base.{(n_base + n_img) // 1000}K.fbin")
    if not os.path.exists(base_fn):
        download(T2I_URL + "base.1B.fbin", base_fn, max_bytes=8 + (n_base + n_img) * d * 4)
        fix_cropped_xbin_header(base_fn, n_base + n_img, d)
    q_fn = download(T2I_URL + "query.public.100K.fbin", os.path.join(rawdir, "query.public.100K.fbin"))
    learn_fn = os.path.join(rawdir, f"query.learn.{args.n_train // 1000}K.fbin")
    if not os.path.exists(learn_fn):
        download(T2I_URL + "query.learn.50M.fbin", learn_fn, max_bytes=8 + args.n_train * d * 4)
        fix_cropped_xbin_header(learn_fn, args.n_train, d)

    allimg = xbin_mmap(base_fn)
    base = np.ascontiguousarray(allimg[:n_base])
    image_queries = np.ascontiguousarray(allimg[n_base:])
    queries = np.ascontiguousarray(xbin_mmap(q_fn)[: args.n_test or 10_000])
    train_q = np.ascontiguousarray(xbin_mmap(learn_fn))
    ds = write_dataset(
        out, "t2i1m", "ip", base, queries, train_q, k_gt=args.k_gt, log=log,
        extra_meta={"source": T2I_URL, "note": "base = first 1M image vectors; queries/train = text queries (cross-modal)"},
    )
    # image->image queries, for the S2 cross-modal mixing scenario
    from annrecall.groundtruth import exact_knn

    sdir = ds.stream_dir("image_queries")
    os.makedirs(sdir, exist_ok=True)
    log(f"  ground truth for {n_img} in-distribution image queries ...")
    D, I = exact_knn(base, image_queries, args.k_gt, "ip", log=log)
    np.save(os.path.join(sdir, "queries.npy"), image_queries)
    np.save(os.path.join(sdir, "gt_I.npy"), I)
    np.save(os.path.join(sdir, "gt_D.npy"), D)


def prep_yfcc(out: str, args) -> None:
    rawdir = os.path.join(out, "raw")
    for fn in [
        "base.10M.u8bin",
        "base.metadata.10M.spmat",
        "query.public.100K.u8bin",
        "query.metadata.public.100K.spmat",
        "GT.public.ibin",
    ]:
        download(YFCC_URL + fn, os.path.join(rawdir, fn))
    with open(os.path.join(out, "README.txt"), "w") as f:
        f.write(
            "Raw Big-ANN'23 filtered-track files. Not yet converted to the standard layout.\n"
            "Load with annrecall.io.xbin_mmap (vectors), read_sparse_matrix (tags), knn_result_read (GT.public.ibin).\n"
        )
    log("  yfcc10m-filtered: raw files downloaded (conversion is a later project stage)")


PREP = {
    "synthetic": prep_synthetic,
    "sift1m": lambda out, a: prep_ann_benchmarks(out, a, "sift-128-euclidean.hdf5", "sift1m", angular=False),
    "glove100": lambda out, a: prep_ann_benchmarks(out, a, "glove-100-angular.hdf5", "glove100", angular=True),
    "t2i1m": prep_t2i,
    "yfcc10m-filtered": prep_yfcc,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help=f"one or more of: {', '.join(DATASETS)}")
    ap.add_argument("--list", action="store_true", help="list datasets and exit")
    ap.add_argument("--root", default=None, help="data root (default: $ANN_DATA_DIR or newest scratch dir)")
    ap.add_argument("--n-train", type=int, default=10_000, help="number of training queries")
    ap.add_argument("--n-test", type=int, default=0, help="cap on test queries (0 = all)")
    ap.add_argument("--n-image-queries", type=int, default=20_000,
                    help="t2i1m: held-out image queries (first 10k feed the S2 stream, the rest can train "
                         "an image-query DARTH model)")
    ap.add_argument("--k-gt", type=int, default=100, help="ground-truth depth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="redo conversion even if meta.json exists (keeps raw/)")
    args = ap.parse_args()

    if args.list or not args.datasets:
        for k, v in DATASETS.items():
            print(f"  {k:18s} {v}")
        return

    root = args.root or data_root()
    os.makedirs(root, exist_ok=True)
    log(f"data root: {root}")
    exp = scratch_expiry(root)
    if exp is not None:
        log(f"NOTE: this scratch directory expires on {exp}. Re-run before then into a newer one.")

    for name in args.datasets:
        if name not in PREP:
            sys.exit(f"unknown dataset {name!r}; choose from {list(DATASETS)}")
        out = os.path.join(root, name)
        if os.path.exists(os.path.join(out, "meta.json")) and not args.force:
            log(f"{name}: already prepared at {out} (use --force to redo)")
            continue
        log(f"{name}: preparing in {out}")
        t0 = time.time()
        PREP[name](out, args)
        log(f"{name}: done in {time.time() - t0:.0f}s")
        if os.path.exists(os.path.join(out, "meta.json")):
            ds = Dataset.load(name, root)
            log(f"  {ds.meta}")
    free = shutil.disk_usage(root).free / 2**30
    log(f"free space under data root: {free:.0f} GiB")


if __name__ == "__main__":
    main()
