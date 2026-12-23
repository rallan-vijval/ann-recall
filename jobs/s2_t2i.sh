#!/usr/bin/env bash
#SBATCH --job-name=s2-t2i
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
#
# S2 cross-modal on Text-to-Image (t2i1m): DARTH is trained on held-out IMAGE queries
# (image_queries 10000:20000), then evaluated on crossmodal_ramp, a stream that starts with
# image queries (image_queries 0:10000) and gradually becomes text queries the model never saw.
# Needs: bash jobs/pipeline_sift1m.sh t2i1m   (download with 20k image queries, index, streams)
#   sbatch jobs/s2_t2i.sh
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
DS=t2i1m
MODEL=k50_ef1024_img
STREAM=crossmodal_ramp

python scripts/train_darth.py $DS --k 50 --ef 1024 --train-stream image_queries --train-slice 10000:20000 --tag $MODEL
python scripts/run_darth.py $DS --model $MODEL --eval-stream $STREAM
python scripts/stream_report.py $DS $STREAM --model $MODEL --window 500
python scripts/run_controller.py $DS --model $MODEL --eval-stream $STREAM \
  --targets 0.90,0.95,0.99 --alphas 0.05,0.10 --audit-rates 0.01,0.05,0.10 --seeds 3 --cold
