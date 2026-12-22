#!/usr/bin/env bash
#SBATCH --job-name=controller
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#
# RQ2/RQ3: the audited adaptive margin (ACI) vs DARTH and a static calibrated margin, on the
# test queries and the S1 noise and S3 topic-shift streams. Needs the DARTH models from
# jobs/darth_sift1m.sh. Expected run time on 8 cores: roughly 2-3 hours (time limit 8 h).
#   sbatch jobs/controller_sift1m.sh            # or: sbatch jobs/controller_sift1m.sh glove100
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
DS="${1:-sift1m}"
MODEL=k50_ef1024
TOPIC=topic_shift_c20
NOISE=noise_ramp_0.3
COMMON=(--targets 0.90,0.95,0.99 --alphas 0.05,0.10 --audit-rates 0.01,0.05,0.10 --seeds 3 --cold)

python scripts/run_controller.py "$DS" --model $MODEL "${COMMON[@]}"
python scripts/run_controller.py "$DS" --model $MODEL --eval-stream $NOISE "${COMMON[@]}"
python scripts/run_controller.py "$DS" --model ${MODEL}_seen-${TOPIC} --eval-stream $TOPIC "${COMMON[@]}"
# RQ3: a cheaper, noisier audit answer key (efSearch 256 instead of 1024) on the topic stream
python scripts/run_controller.py "$DS" --model ${MODEL}_seen-${TOPIC} --eval-stream $TOPIC "${COMMON[@]}" --audit-ef 256
