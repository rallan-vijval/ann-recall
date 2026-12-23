#!/usr/bin/env bash
#SBATCH --job-name=gamma
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#
# ACI step size gamma on the S3 topic-shift stream: larger gamma reacts faster after the
# switch but jitters more. The default gamma = 0.1 is in jobs/controller_sift1m.sh.
# Results go to .../topic_shift_c20/controller/<model>_gamma<g>/.
#   sbatch jobs/gamma_ablation.sh            # or: sbatch jobs/gamma_ablation.sh glove100
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
DS="${1:-sift1m}"
MODEL=k50_ef1024_seen-topic_shift_c20
for G in 0.03 0.3; do
  python scripts/run_controller.py "$DS" --model $MODEL --eval-stream topic_shift_c20 --gamma $G \
    --targets 0.90,0.95,0.99 --alphas 0.05 --audit-rates 0.01,0.05,0.10 --seeds 3 --cold
done
