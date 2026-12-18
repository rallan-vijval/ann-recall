#!/usr/bin/env bash
# Submits the whole SIFT1M baseline as a chain of dependent jobs (run on comps0-3, not via sbatch):
#   bash jobs/pipeline_sift1m.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DS="${1:-sift1m}"
j1=$(sbatch --parsable jobs/download_data.sh "$DS")
j2=$(sbatch --parsable --dependency=afterok:$j1 jobs/build_index.sh "$DS")
j3=$(sbatch --parsable --dependency=afterok:$j1 jobs/make_streams.sh "$DS")
j4=$(sbatch --parsable --dependency=afterok:$j2 jobs/run_baseline.sh "$DS")
j5=$(sbatch --parsable --dependency=afterok:$j2:$j3 jobs/run_baseline.sh "$DS" --eval-stream noise_ramp_0.3)
j6=$(sbatch --parsable --dependency=afterok:$j2:$j3 jobs/run_baseline.sh "$DS" --eval-stream topic_shift_c20)
echo "submitted: download=$j1 build=$j2 streams=$j3 baseline=$j4 noise=$j5 topic=$j6"
echo "watch with: squeue -u \$USER    logs in logs/"
