#!/usr/bin/env bash
#SBATCH --job-name=build-index
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Builds an HNSW index (multi-threaded) and saves it next to the data.
#   sbatch jobs/build_index.sh sift1m --M 32 --efc 200
# SIFT1M with M=32, efC=200 takes roughly 5-15 minutes on 16 cores and ~1 GB RAM.
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
python scripts/build_index.py "${@:-sift1m}"
