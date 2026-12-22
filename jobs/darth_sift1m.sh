#!/usr/bin/env bash
#SBATCH --job-name=darth
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#
# DARTH on one dataset (default sift1m): train the recall predictor, then evaluate it on the
# test queries and on the S1 noise and S3 topic-shift streams. Needs the outputs of
# jobs/pipeline_sift1m.sh (dataset, index, streams). Expected run time on 8 cores: well under 1 h.
#   sbatch jobs/darth_sift1m.sh            # or: sbatch jobs/darth_sift1m.sh glove100
#
# The Python search loop runs one query per core, so --cpus-per-task sets the parallelism.
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
DS="${1:-sift1m}"
K=50
EF=1024
TOPIC=topic_shift_c20
NOISE=noise_ramp_0.3

# 1. predictors: one on all training queries, one only on the "seen" clusters (for S3)
python scripts/train_darth.py "$DS" --k $K --ef $EF
python scripts/train_darth.py "$DS" --k $K --ef $EF --seen-only $TOPIC

# 2. test queries; several safety margins delta show what a fixed (static) margin buys
python scripts/run_darth.py "$DS" --model k${K}_ef${EF} --deltas 0,0.01,0.02,0.05

# 3. shifted streams (RQ1)
python scripts/run_darth.py "$DS" --model k${K}_ef${EF} --eval-stream $NOISE
python scripts/run_darth.py "$DS" --model k${K}_ef${EF}_seen-${TOPIC} --eval-stream $TOPIC
python scripts/stream_report.py "$DS" $NOISE --model k${K}_ef${EF} --window 500
python scripts/stream_report.py "$DS" $TOPIC --model k${K}_ef${EF}_seen-${TOPIC} --window 500
