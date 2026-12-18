"""Readers and writers for the vector file formats used by ANN benchmarks.

* TEXMEX:   .fvecs / .ivecs / .bvecs  (each row prefixed by its dimension)
* Big-ANN:  .fbin / .u8bin / .ibin    (header: uint32 n, uint32 d, then n*d values)
* Big-ANN ground truth: uint32 n, uint32 k, int32 ids[n*k], float32 dists[n*k]
* Big-ANN filter metadata: .spmat     (CSR sparse matrix)
"""

from __future__ import annotations

import os

import numpy as np


# --------------------------------------------------------------------------- TEXMEX
def _vecs_read(path: str, dtype: str) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        return np.zeros((0, 0), dtype=dtype)
    d = int(raw[0])
    out = raw.reshape(-1, d + 1)[:, 1:]
    return out.view(dtype) if dtype == "float32" else out.copy()


def fvecs_read(path: str) -> np.ndarray:
    return np.ascontiguousarray(_vecs_read(path, "float32"))


def ivecs_read(path: str) -> np.ndarray:
    return np.ascontiguousarray(_vecs_read(path, "int32"))


def bvecs_mmap(path: str) -> np.ndarray:
    x = np.memmap(path, dtype="uint8", mode="r")
    d = int(x[:4].view("int32")[0])
    return x.reshape(-1, d + 4)[:, 4:]


def fvecs_write(x: np.ndarray, path: str) -> None:
    x = np.ascontiguousarray(x, dtype="float32")
    n, d = x.shape
    out = np.empty((n, d + 1), dtype="float32")
    out[:, 0] = np.array([d], dtype="int32").view("float32")[0]
    out[:, 1:] = x
    out.tofile(path)


# --------------------------------------------------------------------------- Big-ANN
_BIN_DTYPES = {".fbin": "float32", ".u8bin": "uint8", ".i8bin": "int8", ".ibin": "int32"}


def xbin_mmap(path: str, dtype: str | None = None, maxn: int = -1) -> np.ndarray:
    """Memory-map a Big-ANN .fbin/.u8bin/.ibin file (optionally only the first maxn rows)."""
    if dtype is None:
        dtype = _BIN_DTYPES[os.path.splitext(path)[1]]
    n, d = map(int, np.fromfile(path, dtype="uint32", count=2))
    expected = 8 + n * d * np.dtype(dtype).itemsize
    actual = os.stat(path).st_size
    if actual != expected:
        raise ValueError(f"{path}: header says {n}x{d} {dtype} ({expected} B) but file is {actual} B")
    if maxn > 0:
        n = min(n, maxn)
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))


def xbin_write(x: np.ndarray, path: str) -> None:
    n, d = x.shape
    with open(path, "wb") as f:
        np.array([n, d], dtype="uint32").tofile(f)
        np.ascontiguousarray(x).tofile(f)


def fix_cropped_xbin_header(path: str, n: int, d: int) -> None:
    """After downloading only the first n rows of a Big-ANN file, rewrite its header."""
    header = np.memmap(path, dtype="uint32", mode="r+", shape=2)
    header[0], header[1] = n, d
    header.flush()
    del header


def knn_result_read(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Big-ANN ground-truth file -> (ids [n,k] int32, dists [n,k] float32)."""
    n, k = map(int, np.fromfile(path, dtype="uint32", count=2))
    expected = 8 + n * k * 8
    if os.stat(path).st_size != expected:
        raise ValueError(f"{path}: unexpected size for {n}x{k} knn result")
    with open(path, "rb") as f:
        f.seek(8)
        ids = np.fromfile(f, dtype="int32", count=n * k).reshape(n, k)
        dists = np.fromfile(f, dtype="float32", count=n * k).reshape(n, k)
    return ids, dists


def read_sparse_matrix(path: str, do_mmap: bool = False):
    """Big-ANN .spmat (CSR) -> scipy.sparse.csr_matrix. Used for YFCC filter tags."""
    from scipy.sparse import csr_matrix

    with open(path, "rb") as f:
        nrow, ncol, nnz = map(int, np.fromfile(f, dtype="int64", count=3))
    ofs = 3 * 8
    if do_mmap:
        indptr = np.memmap(path, dtype="int64", mode="r", offset=ofs, shape=nrow + 1)
        ofs += indptr.nbytes
        indices = np.memmap(path, dtype="int32", mode="r", offset=ofs, shape=nnz)
        ofs += indices.nbytes
        data = np.memmap(path, dtype="float32", mode="r", offset=ofs, shape=nnz)
    else:
        with open(path, "rb") as f:
            f.seek(ofs)
            indptr = np.fromfile(f, dtype="int64", count=nrow + 1)
            indices = np.fromfile(f, dtype="int32", count=nnz)
            data = np.fromfile(f, dtype="float32", count=nnz)
    assert indptr[-1] == nnz, f"{path}: corrupt spmat"
    return csr_matrix((data, indices, indptr), shape=(nrow, ncol))
