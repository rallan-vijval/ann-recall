#!/usr/bin/env bash
#SBATCH --job-name=s2-ctrl
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
#
# S2 cross-modal controller, rerun after fixing the audit random stream (seed 0 used to audit
# almost only text queries). Uses the image-query DARTH model from jobs/s2_t2i.sh. Two answer keys:
#   ef=1024 (default)  -> .../crossmodal_ramp/controller/k50_ef1024_img/
#   ef=4096 (more accurate on text queries, costlier) -> .../k50_ef1024_img_auditef4096/
#   sbatch jobs/s2_controller.sh
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
DS=t2i1m
MODEL=k50_ef1024_img
STREAM=crossmodal_ramp
COMMON=(--targets 0.90,0.95,0.99 --alphas 0.05,0.10 --audit-rates 0.01,0.05,0.10 --seeds 3 --cold)

python scripts/run_controller.py $DS --model $MODEL --eval-stream $STREAM "${COMMON[@]}"
python scripts/run_controller.py $DS --model $MODEL --eval-stream $STREAM "${COMMON[@]}" --audit-ef 4096
