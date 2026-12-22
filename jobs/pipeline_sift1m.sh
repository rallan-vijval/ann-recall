#!/usr/bin/env bash
# Submits the whole SIFT1M baseline as a chain of dependent jobs (run on comps0-3, not via sbatch):
#   bash jobs/pipeline_sift1m.sh
# Uses Recall@50: with k=10, recall moves in steps of 0.1, so targets like 0.95 behave like 1.0.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DS="${1:-sift1m}"
BASE_ARGS=(--k 50 --targets 0.80,0.90,0.95,0.99)
j1=$(sbatch --parsable jobs/download_data.sh "$DS")
j2=$(sbatch --parsable --dependency=afterok:$j1 jobs/build_index.sh "$DS")
j3=$(sbatch --parsable --dependency=afterok:$j1 jobs/make_streams.sh "$DS")
j4=$(sbatch --parsable --dependency=afterok:$j2 jobs/run_baseline.sh "$DS" "${BASE_ARGS[@]}")
j5=$(sbatch --parsable --dependency=afterok:$j2:$j3 jobs/run_baseline.sh "$DS" "${BASE_ARGS[@]}" --eval-stream noise_ramp_0.3)
j6=$(sbatch --parsable --dependency=afterok:$j2:$j3 jobs/run_baseline.sh "$DS" "${BASE_ARGS[@]}" --eval-stream topic_shift_c20)
echo "submitted: download=$j1 build=$j2 streams=$j3 baseline=$j4 noise=$j5 topic=$j6"
echo "watch with: squeue -u \$USER    logs in logs/"
