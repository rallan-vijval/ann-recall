#!/usr/bin/env bash
#SBATCH --job-name=glove-lowt
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
#
# GloVe-100 controller at recall targets the index can actually deliver. With k=50 and
# efSearch 1024, 9% of GloVe queries cannot reach 0.90 and 40% cannot reach 0.99, so the
# first controller run (0.90/0.95/0.99) mostly measured infeasibility. This reruns at
# 0.80/0.85/0.90 (unreachable at 0.80: 1.6%, at 0.90: 9%). Results go to .../controller/<model>_lowt/,
# so the first run is kept. Uses the existing DARTH models; no retraining.
#   sbatch jobs/glove_low_targets.sh
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
DS=glove100
MODEL=k50_ef1024
TOPIC=topic_shift_c20
NOISE=noise_ramp_0.3
COMMON=(--targets 0.80,0.85,0.90 --alphas 0.05,0.10 --audit-rates 0.01,0.05,0.10 --seeds 3 --cold --tag lowt)

python scripts/run_controller.py $DS --model $MODEL "${COMMON[@]}"
python scripts/run_controller.py $DS --model $MODEL --eval-stream $NOISE "${COMMON[@]}"
python scripts/run_controller.py $DS --model ${MODEL}_seen-${TOPIC} --eval-stream $TOPIC "${COMMON[@]}"
