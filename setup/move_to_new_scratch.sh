#!/usr/bin/env bash
# Scratch directories under /scratch/scratch-space/expires-* vanish on their expiry date.
# This copies your data to the directory with the latest expiry and updates .env.cluster.
#
#   bash setup/move_to_new_scratch.sh          (run on comps0-3; do not run while jobs are using the data)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/.env.cluster"
source "$VENV/bin/activate"

OLD="${ANN_DATA_DIR:?ANN_DATA_DIR not set in .env.cluster}"
NEW="$(python -c 'from annrecall.data import latest_scratch_dir; print(latest_scratch_dir())')/$USER/ann-recall"
if [[ "$OLD" == "$NEW" ]]; then
  echo "Already in the newest scratch dir: $OLD"; exit 0
fi
echo "Copying $OLD -> $NEW (raw downloads included)"
mkdir -p "$NEW"
rsync -a --info=progress2 "$OLD/" "$NEW/"
sed -i "s#^export ANN_DATA_DIR=.*#export ANN_DATA_DIR=\"$NEW\"#" "$REPO/.env.cluster"
echo "Updated .env.cluster: ANN_DATA_DIR=$NEW"
