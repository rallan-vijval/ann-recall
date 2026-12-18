#!/usr/bin/env bash
# Sourced by every job script. Activates the venv, pins the data dir, sets thread counts.
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ ! -f "$REPO/jobs/common.sh" ]]; then
  echo "ERROR: submit jobs from the repository root (cd ~/ann-recall && sbatch jobs/...)" >&2
  exit 1
fi
cd "$REPO"

if [[ -f "$REPO/.env.cluster" ]]; then
  # shellcheck disable=SC1091
  source "$REPO/.env.cluster"
fi
VENV="${VENV:-$HOME/venvs/ann-recall}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Use exactly the cores Slurm gave us (FAISS/OpenMP would otherwise see every core on the node).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

echo "== job ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-}) on $(hostname) at $(date)"
echo "== cpus=${SLURM_CPUS_PER_TASK:-?} mem=${SLURM_MEM_PER_NODE:-?}MB partition=${SLURM_JOB_PARTITION:-?}"
echo "== cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
echo "== venv=$VENV  ANN_DATA_DIR=${ANN_DATA_DIR:-<auto: newest scratch dir>}"
if [[ -n "${ANN_DATA_DIR:-}" ]]; then
  python - <<'PY'
import datetime, os
from annrecall.data import scratch_expiry
e = scratch_expiry(os.environ["ANN_DATA_DIR"])
if e:
    days = (e - datetime.date.today()).days
    print(f"== data dir expires {e} ({days} days)" + ("  <-- run setup/move_to_new_scratch.sh soon!" if days < 4 else ""))
PY
fi
