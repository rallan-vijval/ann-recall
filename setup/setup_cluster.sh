#!/usr/bin/env bash
# One-time setup on a UofT CS compute server (comps0.cs .. comps3.cs).
#
#   cd ~/ann-recall && bash setup/setup_cluster.sh
#
# 1. creates a Python venv (default ~/venvs/ann-recall, override with VENV=...)
# 2. installs requirements.txt and this repo (editable)
# 3. picks the scratch directory with the latest expiry and pins it in .env.cluster
#    so every Slurm job uses the same data location
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/venvs/ann-recall}"
PYTHON="${PYTHON:-python3}"

case "$(hostname)" in
  comps*) ;;
  *) echo "NOTE: you are on $(hostname), not comps0-3. That is fine for a laptop install." ;;
esac

echo "== Python: $($PYTHON --version) at $(command -v $PYTHON)"
"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 9):
    sys.exit("Python >= 3.9 needed. Try PYTHON=python3.11 bash setup/setup_cluster.sh, or `module avail python`.")
PY

if [[ ! -d "$VENV" ]]; then
  echo "== creating venv $VENV"
  "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --no-cache-dir --upgrade pip wheel
pip install --no-cache-dir -r "$REPO/requirements.txt"
pip install --no-cache-dir -e "$REPO"

mkdir -p "$REPO/logs"

# ---- scratch directory
if [[ -d /scratch/scratch-space ]]; then
  SCRATCH_DIR="$(python -c 'from annrecall.data import latest_scratch_dir; print(latest_scratch_dir() or "")')"
  if [[ -n "$SCRATCH_DIR" ]]; then
    DATA="$SCRATCH_DIR/$USER/ann-recall"
    mkdir -p "$DATA"
    cat > "$REPO/.env.cluster" <<ENV
# Written by setup/setup_cluster.sh on $(date). Sourced by every job in jobs/.
# Scratch directories expire! Move with: bash setup/move_to_new_scratch.sh
export VENV="$VENV"
export ANN_DATA_DIR="$DATA"
ENV
    echo "== data dir pinned to $DATA (see .env.cluster)"
  fi
else
  echo "== /scratch/scratch-space not visible from $(hostname); ANN_DATA_DIR not pinned"
  echo "export VENV=\"$VENV\"" > "$REPO/.env.cluster"
fi

echo
echo "Done. Next:"
echo "  sbatch jobs/smoke_test.sh            # from $REPO"
echo "  squeue -u \$USER; cat logs/smoke-test-<jobid>.out"
