#!/usr/bin/env bash
#SBATCH --job-name=download-data
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Downloads datasets into scratch and computes exact ground truth.
#   sbatch jobs/download_data.sh sift1m glove100
#   sbatch jobs/download_data.sh t2i1m
# Downloads can also be run directly on comps0-3 (they mostly wait on the network),
# but the ground-truth step uses CPU, so a job is the polite choice.
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
python scripts/download_data.py "${@:-sift1m}"
