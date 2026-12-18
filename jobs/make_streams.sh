#!/usr/bin/env bash
#SBATCH --job-name=make-streams
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Builds the shifted query streams for one dataset (S1 noise + S3 topic drift;
# plus S2 cross-modal for t2i1m), each with exact ground truth.
#   sbatch jobs/make_streams.sh sift1m
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
DS="${1:-sift1m}"
python scripts/make_shifted_queries.py "$DS" noise --max-noise 0.3
python scripts/make_shifted_queries.py "$DS" topic --clusters 20
if [[ "$DS" == t2i* ]]; then
  python scripts/make_shifted_queries.py "$DS" crossmodal
fi
