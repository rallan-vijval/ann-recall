#!/usr/bin/env bash
#SBATCH --job-name=baseline
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# For latency numbers that are comparable across runs, pin a CPU model, e.g.:
##SBATCH --constraint=Threadripper_2990WX
#
# efSearch sweep + recall-contract baselines. The per-query loop is single-threaded,
# so extra cores only speed up the batched QPS measurement. Build the index first
# (jobs/build_index.sh) so this job does not spend its cores on building.
#   sbatch jobs/run_baseline.sh sift1m --k 50
#   sbatch jobs/run_baseline.sh sift1m --k 50 --eval-stream noise_ramp_0.3
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
python scripts/run_baseline.py "${@:-sift1m}"
