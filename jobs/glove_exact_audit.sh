#!/usr/bin/env bash
#SBATCH --job-name=glove-exact
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
#
# GloVe-100 controller at the low targets with an EXACT audit answer key (the stored ground
# truth). With the usual key (an ef=1024 search, mean recall about 0.97 on GloVe) ACI misses many
# failures and overshoots alpha; this run tests whether accurate audits fix that. The audit cost
# is counted as a brute-force scan (n_base distance computations per audit), an idealised bound.
# Results go to .../controller/<model>_auditexact_lowt/.
#   sbatch jobs/glove_exact_audit.sh
source "${SLURM_SUBMIT_DIR:-.}/jobs/common.sh"
DS=glove100
MODEL=k50_ef1024
TOPIC=topic_shift_c20
NOISE=noise_ramp_0.3
COMMON=(--targets 0.80,0.85,0.90 --alphas 0.05,0.10 --audit-rates 0.01,0.05,0.10 --seeds 3 --cold --tag lowt --audit-exact)

python scripts/run_controller.py $DS --model $MODEL "${COMMON[@]}"
python scripts/run_controller.py $DS --model $MODEL --eval-stream $NOISE "${COMMON[@]}"
python scripts/run_controller.py $DS --model ${MODEL}_seen-${TOPIC} --eval-stream $TOPIC "${COMMON[@]}"
