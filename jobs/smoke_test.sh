#!/usr/bin/env bash
#SBATCH --job-name=smoke-test
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#
# Checks the venv, libraries, and every script on a tiny synthetic dataset. ~1 minute.
#   sbatch jobs/smoke_test.sh
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
python scripts/smoke_test.py
