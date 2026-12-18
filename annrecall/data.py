"""Where data lives, and a uniform on-disk layout for every dataset.

Every prepared dataset is a directory ``$ANN_DATA_DIR/<name>/`` containing

    meta.json            {"name", "metric": "l2"|"ip", "dim", "n_base", ...}
    base.npy             [n_base, dim]  vectors that get indexed
    queries.npy          [n_test, dim]  evaluation queries
    train_queries.npy    [n_train, dim] queries for tuning / training predictors
    gt_test_I.npy        [n_test, K]    exact neighbour ids for queries.npy
    gt_test_D.npy        [n_test, K]    their distances
    gt_train_I.npy, gt_train_D.npy      same for train_queries.npy

Extra query sets (e.g. shifted streams) live in ``<name>/streams/<stream>/``
with ``queries.npy`` + ``gt_I.npy`` + ``gt_D.npy`` (+ optional ``labels.npy``).

The data root is resolved in this order:
  1. the ``ANN_DATA_DIR`` environment variable
  2. ``/scratch/scratch-space/expires-<latest>/$USER/ann-recall`` (UofT CS Slurm scratch)
  3. ``./data`` in the repository
"""

from __future__ import annotations

import datetime as _dt
import getpass
import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np

SCRATCH_ROOT = "/scratch/scratch-space"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_expiry(dirname: str) -> _dt.date | None:
    # names look like "expires-2026-Dec-31"
    stem = os.path.basename(dirname.rstrip("/")).replace("expires-", "")
    for fmt in ("%Y-%b-%d", "%Y-%m-%d"):
        try:
            return _dt.datetime.strptime(stem, fmt).date()
        except ValueError:
            pass
    return None


def latest_scratch_dir() -> str | None:
    """The /scratch/scratch-space/expires-* directory with the latest expiry date."""
    cands = [(d, _parse_expiry(d)) for d in glob.glob(os.path.join(SCRATCH_ROOT, "expires-*"))]
    cands = [(d, e) for d, e in cands if e is not None and os.path.isdir(d)]
    if not cands:
        return None
    return max(cands, key=lambda t: t[1])[0]


def data_root(create: bool = True) -> str:
    root = os.environ.get("ANN_DATA_DIR")
    if not root:
        scratch = latest_scratch_dir()
        if scratch is not None:
            root = os.path.join(scratch, getpass.getuser(), "ann-recall")
        else:
            root = os.path.join(REPO_ROOT, "data")
    if create:
        os.makedirs(root, exist_ok=True)
    return root


def results_root(create: bool = True) -> str:
    root = os.environ.get("ANN_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
    if create:
        os.makedirs(root, exist_ok=True)
    return root


def scratch_expiry(path: str) -> _dt.date | None:
    """If path is inside an expires-* scratch dir, return that expiry date."""
    for part in os.path.abspath(path).split(os.sep):
        if part.startswith("expires-"):
            return _parse_expiry(part)
    return None


@dataclass
class Dataset:
    name: str
    path: str
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, name: str, root: str | None = None) -> "Dataset":
        root = root or data_root(create=False)
        path = os.path.join(root, name)
        meta_path = os.path.join(path, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Dataset '{name}' not prepared at {path}. "
                f"Run: python scripts/download_data.py {name}"
            )
        with open(meta_path) as f:
            meta = json.load(f)
        return cls(name=name, path=path, meta=meta)

    # --- arrays (memory-mapped; call np.ascontiguousarray before passing to faiss)
    def _npy(self, fn: str, mmap: bool = True) -> np.ndarray:
        return np.load(os.path.join(self.path, fn), mmap_mode="r" if mmap else None)

    @property
    def metric(self) -> str:
        return self.meta["metric"]

    @property
    def dim(self) -> int:
        return int(self.meta["dim"])

    def base(self, mmap: bool = True) -> np.ndarray:
        return self._npy("base.npy", mmap)

    def queries(self, split: str = "test") -> np.ndarray:
        return self._npy("queries.npy" if split == "test" else "train_queries.npy", mmap=False)

    def groundtruth(self, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
        return self._npy(f"gt_{split}_I.npy", False), self._npy(f"gt_{split}_D.npy", False)

    # --- extra query streams (shifted workloads)
    def stream_dir(self, stream: str) -> str:
        return os.path.join(self.path, "streams", stream)

    def stream(self, stream: str) -> dict[str, np.ndarray]:
        d = self.stream_dir(stream)
        out = {
            "queries": np.load(os.path.join(d, "queries.npy")),
            "gt_I": np.load(os.path.join(d, "gt_I.npy")),
            "gt_D": np.load(os.path.join(d, "gt_D.npy")),
        }
        lab = os.path.join(d, "labels.npy")
        if os.path.exists(lab):
            out["labels"] = np.load(lab)
        return out

    def list_streams(self) -> list[str]:
        d = os.path.join(self.path, "streams")
        return sorted(os.listdir(d)) if os.path.isdir(d) else []


def write_dataset(
    path: str,
    name: str,
    metric: str,
    base: np.ndarray,
    queries: np.ndarray,
    train_queries: np.ndarray,
    k_gt: int = 100,
    extra_meta: dict | None = None,
    log=print,
) -> Dataset:
    """Save arrays in the standard layout and compute exact ground truth for both query sets."""
    from .groundtruth import exact_knn

    os.makedirs(path, exist_ok=True)
    base = np.ascontiguousarray(base, dtype="float32")
    queries = np.ascontiguousarray(queries, dtype="float32")
    train_queries = np.ascontiguousarray(train_queries, dtype="float32")
    np.save(os.path.join(path, "base.npy"), base)
    np.save(os.path.join(path, "queries.npy"), queries)
    np.save(os.path.join(path, "train_queries.npy"), train_queries)
    for split, q in (("test", queries), ("train", train_queries)):
        log(f"  exact {k_gt}-NN ground truth for {len(q)} {split} queries over {len(base)} vectors ...")
        D, I = exact_knn(base, q, k_gt, metric)
        np.save(os.path.join(path, f"gt_{split}_I.npy"), I)
        np.save(os.path.join(path, f"gt_{split}_D.npy"), D)
    meta = {
        "name": name,
        "metric": metric,
        "dim": int(base.shape[1]),
        "n_base": int(base.shape[0]),
        "n_test": int(queries.shape[0]),
        "n_train": int(train_queries.shape[0]),
        "k_gt": int(k_gt),
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    meta.update(extra_meta or {})
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return Dataset(name=name, path=path, meta=meta)


def make_synthetic(
    n_base: int = 20_000,
    n_test: int = 1_000,
    n_train: int = 2_000,
    dim: int = 32,
    n_clusters: int = 50,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian-mixture data: small and clustered, so HNSW behaves non-trivially. For smoke tests."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 4, size=(n_clusters, dim)).astype("float32")

    def sample(n):
        c = rng.integers(0, n_clusters, size=n)
        return (centers[c] + rng.normal(0, 1, size=(n, dim))).astype("float32")

    return sample(n_base), sample(n_test), sample(n_train)
