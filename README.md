# ann-recall

Starter code for the CSC2508 project **Robust Declarative Recall for Graph-Based Vector Search**.

A user declares a recall target `Rt` (say 0.95) instead of tuning HNSW's `efSearch`.
Learned methods such as DARTH stop each search once a model predicts `Rt` is reached.
This project asks whether that promise still holds when the query workload shifts
(noise, cross-modal queries, topic drift, filters), and tests an audited online
controller that widens or narrows a stopping margin to keep the violation rate near α.

This repository currently contains **stage 1**: data, HNSW baselines, and the
measurement harness everything else will be compared against.

| Piece | File |
| --- | --- |
| Dataset download + exact ground truth | `scripts/download_data.py` |
| Build an HNSW index (FAISS or hnswlib) | `scripts/build_index.py` |
| efSearch sweep, per-query recall/cost, recall-contract baselines | `scripts/run_baseline.py` |
| Shifted query streams (S1 noise, S2 cross-modal, S3 topic drift) | `scripts/make_shifted_queries.py` |
| End-to-end check on synthetic data | `scripts/smoke_test.py` |
| Slurm job files | `jobs/` |
| Library code (I/O, ground truth, HNSW wrapper, metrics) | `annrecall/` |

---

## 1. Setup on the UofT CS Slurm cluster

### 1.1 Get the code onto the cluster

Log in to a compute server (jobs are submitted from these, never run heavy work on them):

```bash
ssh <cs-username>@comps0.cs.toronto.edu   # your CS account name; comps0..comps3 all work
git clone https://github.com/rallan-vijval/ann-recall.git ~/ann-recall
cd ~/ann-recall
```

### 1.2 Create the Python environment (once)

```bash
bash setup/setup_cluster.sh
```

This:

1. creates a venv at `~/venvs/ann-recall` (override: `VENV=/path bash setup/setup_cluster.sh`),
2. installs `requirements.txt` and this repo in editable mode,
3. picks the scratch directory with the latest expiry date under
   `/scratch/scratch-space/expires-*`, creates `<that dir>/$USER/ann-recall`, and pins it
   in `.env.cluster` so every job reads and writes the same place.

If the default `python3` is older than 3.9, run `PYTHON=python3.11 bash setup/setup_cluster.sh`
(check what exists with `ls /usr/bin/python3*`).

To work interactively on a comps server: `source ~/venvs/ann-recall/bin/activate && source .env.cluster`.

### 1.3 Smoke test (about 1 minute)

```bash
sbatch jobs/smoke_test.sh
squeue -u $USER                     # wait until it disappears
cat logs/smoke-test-<jobid>.out     # should end with "SMOKE TEST PASSED"
```

### 1.4 The SIFT1M baseline

Either submit the whole chain at once (each job waits for the one it needs):

```bash
bash jobs/pipeline_sift1m.sh
```

or step by step:

```bash
sbatch jobs/download_data.sh sift1m                      # download + exact ground truth
sbatch jobs/build_index.sh sift1m --M 32 --efc 200       # HNSW build, 16 cores
sbatch jobs/make_streams.sh sift1m                       # S1 noise + S3 topic-drift streams
sbatch jobs/run_baseline.sh sift1m --k 50                # sweep + contract table (k=50 for targets >= 0.95)
sbatch jobs/run_baseline.sh sift1m --k 50 --eval-stream noise_ramp_0.3
sbatch jobs/run_baseline.sh sift1m --k 50 --eval-stream topic_shift_c20
```

Results land in `results/<dataset>/<index-tag>/<test|stream>/` inside the repo (small CSV/NPZ files;
set `ANN_RESULTS_DIR` to put them elsewhere). The job log prints the contract table.

### 1.5 Cluster notes that matter for this project

- **Partition.** Everything here is CPU-only: use `--partition=cpunodes` (the job files already do).
  Check free nodes with `slurm_report -c` or `sinfo -p cpunodes`.
- **Ask only for what you need.** Usage is fair-share billed (1 core-second per core, 1 per
  0.25 GB of RAM per second), and you are billed for the time a resource is held, not used.
  The job files request modest amounts. The defaults if you ask for nothing are 1 core,
  4 GB per core and 12 hours; the cluster maximum is 5 days (`-t 5-0`).
- **Do not use `--get-user-env` or `--export=ALL,...`** in `sbatch`: jobs will fail to start on
  this cluster. The job files activate the venv themselves via `jobs/common.sh`, so they do not
  depend on the environment you submit from. (`--export=NONE` also implies `--get-user-env`, so avoid it too.)
- **Submit from the repo root.** `jobs/common.sh` uses `$SLURM_SUBMIT_DIR` to find the repo,
  and logs go to `logs/`.
- **Threads.** `jobs/common.sh` sets `OMP_NUM_THREADS` to `$SLURM_CPUS_PER_TASK`, so FAISS uses
  exactly the cores you were given rather than every core on the node.
- **Timing consistency.** Nodes differ (Threadripper 1950X, 2990WX, Xeon Gold, EPYC). The main cost
  metric is distance computations, which does not depend on hardware. If you report latencies,
  pin a CPU type with `#SBATCH --constraint=Threadripper_2990WX` (commented out in
  `jobs/run_baseline.sh`) and run all compared methods on the same type.
- **Interactive shells** are billed for their whole duration and killed after 10 idle hours.
  For quick debugging: `srun --partition cpunodes -c 4 --mem=8G -t 60 --pty bash --login`, then exit.
- **Check finished jobs** with `sacct` on the cluster head node, e.g.
  `sacct --format JobID,JobName,State,Elapsed,MaxRSS,ExitCode`.

### 1.6 Scratch space expires

`/scratch/scratch-space/expires-YYYY-Mon-DD/` directories last about 15 days, and data inside
is deleted on that date. Every job prints how many days the pinned directory has left.
Before it runs out (and while no jobs are running):

```bash
bash setup/move_to_new_scratch.sh     # rsyncs to the newest expires-* dir and updates .env.cluster
```

Raw downloads are kept in `<dataset>/raw/`, so if data is lost, re-running `download_data.py`
redoes everything. Indexes are cheap to rebuild. Results live in the repo, not in scratch.

---

## 2. Running on a laptop

Everything also runs locally; SIFT1M needs about 2 GB of RAM for the index plus data.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/smoke_test.py
export ANN_DATA_DIR=$PWD/data          # default when no scratch dir exists
python scripts/download_data.py sift1m
python scripts/run_baseline.py sift1m  # builds the index on first use
```

---

## 3. Datasets

`python scripts/download_data.py --list`

| Name | Size | Metric | Train queries | Notes |
| --- | --- | --- | --- | --- |
| `synthetic` | 20k x 32 | L2 | 2k | Gaussian mixture, generated locally, for tests |
| `sift1m` | 990k x 128 | L2 | 10k held out from base | ann-benchmarks HDF5 |
| `glove100` | 1.17M x 100 | inner product on normalised vectors (= angular) | 10k held out from base | ann-benchmarks HDF5 |
| `t2i1m` | 1M x 200 | inner product | 10k official text "learn" queries | first 1M image vectors of Yandex Text-to-Image; test queries are text (cross-modal). Also an `image_queries` stream of 10k held-out image vectors for S2 |
| `yfcc10m-filtered` | 10M x 192 uint8 | L2 | | Big-ANN'23 filtered track. Raw files only for now (S4, later stage) |

All prepared datasets share one layout (`annrecall/data.py`): `base.npy`, `queries.npy`,
`train_queries.npy`, exact top-100 ground truth `gt_{test,train}_{I,D}.npy`, and `meta.json`.

**Why hold out train queries?** ann-benchmarks files only include test queries. Tuning a fixed `ef`
or training a DARTH-style predictor on the test queries would leak, so `--n-train` base vectors are
removed from the index and used as training queries.

**Shifted streams** (`scripts/make_shifted_queries.py`) are saved under `<dataset>/streams/<name>/`
with their own exact ground truth and a per-query `labels.npy`:

- `noise_ramp_0.3` (S1): test queries with Gaussian noise whose relative norm grows from 0 to 0.3.
- `topic_shift_c20` (S3): k-means on the base into 20 clusters; the stream switches halfway from
  "seen" to "unseen" clusters. `train_seen.npy` says which training queries to keep so a
  predictor never sees the unseen clusters.
- `crossmodal_ramp` (S2, `t2i1m` only): share of text queries among image queries rises from 0 to 1.

---

## 4. What `run_baseline.py` measures

For the train queries and the evaluation queries (test set or a stream), at each `efSearch` in
the grid (default 10 to 1024), it searches **one query at a time on one thread** and records
per-query Recall@k, distance computations (`ndis`), graph hops and latency. It also records
multi-threaded batch QPS.

Then, for each target `Rt` in `--targets`, it fills `contract.csv` with three baselines:

| Method | How ef is chosen | Role |
| --- | --- | --- |
| `fixed_ef_mean` | smallest ef whose **mean** train recall ≥ Rt | how ef is usually tuned; expect a high violation rate |
| `fixed_ef_alpha` | smallest ef whose train violation rate ≤ α (`--alpha`, default 0.1) | conservative static baseline, same α as the proposed controller |
| `oracle` | per query, smallest ef in the grid that reaches Rt | lower bound on cost for any adaptive stopping method |

Columns: `violation_rate` (share of queries with recall < Rt, the main RQ1 metric), `p5_recall`,
`mean_shortfall`, `mean_ndis` (cost), `mean_latency_us`.

`sweep_<split>.npz` keeps the full `[n_queries, n_efs]` matrices for recall, ndis, hops and latency,
so you can recompute anything (windowed violation rates on streams, per-query difficulty,
labels for a predictor) without searching again. See `annrecall/metrics.py` for
`windowed_violation_rate` and `min_ef_to_reach`.

**Note on k.** With k = 10, recall only takes values 0, 0.1, ..., 1, so Rt = 0.95 behaves like
Rt = 1.0. DARTH reports k in {10, 25, 50, 75, 100}; use `--k 50` or `--k 100` to make targets like
0.95 meaningful. Ground truth is stored to depth 100.

---

## 5. Next stages (from the proposal)

1. **Reproduce DARTH** ([paper](https://arxiv.org/abs/2505.19001), [project page with code link](https://mchatzakis.github.io/declarative-recall/)).
   Its C++ search loop logs features during the search and stops on a LightGBM prediction.
   If it is hard to build or extend on the cluster, the proposal's fallback is to reimplement
   the search loop in Python over the FAISS graph (`faiss.vector_to_array(index.hnsw.neighbors)` and `index.hnsw.offsets` give the neighbour lists).
   The ef sweep matrices here already give LAET-style labels (the per-query ef needed for each target).
2. **RQ1:** run DARTH and the baselines above on every stream and plot `windowed_violation_rate`
   along the stream.
3. **RQ2:** the audited controller. Stop when predicted recall ≥ Rt + δ; on about 1% of queries
   compute exact recall r and update `δ ← max(0, δ + γ(1[r < Rt] − α))`.
4. **RQ3:** report the speedup kept after audit cost, and recovery time after the topic switch.
5. **S4 filters** on `yfcc10m-filtered` (raw files already downloadable; readers in `annrecall/io.py`).

---

## 6. Repository layout

```
annrecall/            library code
  data.py             data-root resolution (scratch), standard dataset layout, synthetic data
  io.py               fvecs/ivecs/bvecs, Big-ANN fbin/u8bin/ibin, ground-truth and spmat readers
  groundtruth.py      exact k-NN with FAISS brute force (chunked, works on memory-mapped data)
  hnsw.py             HNSW wrapper: build/save/load, batched search, per-query search with ndis/hops/latency
  metrics.py          Recall@k, contract summary (violation rate etc.), windowed violations, oracle ef
scripts/              command-line entry points (each has --help)
jobs/                 sbatch files; common.sh is sourced by all of them
setup/                cluster setup and scratch migration
logs/                 Slurm output (git-ignored)
results/              experiment outputs (git-ignored; commit the ones you want to keep with git add -f)
```
