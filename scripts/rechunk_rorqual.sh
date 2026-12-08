#!/bin/bash

#SBATCH --job-name=rechunk
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --cpus-per-task=16         # CPU only: decompress / recompress in parallel (no GPU needed)
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH -o outs/%x-%j_%a.out       # relative to the submit dir; `mkdir -p outs` in the repo root first

# One-off: rewrite the released LeWM datasets with one frame per chunk (scripts/rechunk_h5.py), in place under
# $STABLEWM_HOME/datasets. They store 100 frames per compressed chunk, so every training sample decompresses one or
# two 15 MB chunks to use 4 frames (~4 ms of a DataLoader worker's ~5 ms per sample on TwoRoom); with one frame per
# chunk the read is ~10x cheaper. The frames are identical, so results and older checkpoints are unaffected.
#
# Each file is written to <file>.rechunk.tmp, compared with the original in full (every frame, every other dataset
# and attribute), and only then swapped in: the original is kept as <file>.chunk100, the new file takes its path, so
# training, evaluation and staging need no change. Delete <file>.chunk100 once a run on the new file looks right.
# Needs free $SCRATCH quota of about one copy of each file while it runs (check with `diskusage_report`).
# Scene (recorded by collect.py) is already one frame per chunk; the script says so and leaves it alone.
#
# Submit from the repo root, one array task per dataset (in parallel):
#   sbatch --array=0-3 scripts/rechunk_rorqual.sh                         # tworoom pusht reacher cube
#   sbatch --array=0 scripts/rechunk_rorqual.sh                           # TwoRoom only (minutes)
#   sbatch --array=0 --export=ALL,ENVS="cube" scripts/rechunk_rorqual.sh
# Without --array every dataset in ENVS is done in turn. NO_SWAP=1 leaves the checked file at <file>.rechunk.tmp.
# Do not start it while jobs for that dataset are staging: jobs already running keep the file they opened.

ENVS=(${ENVS:-tworoom pusht reacher cube})
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    [ "$SLURM_ARRAY_TASK_ID" -lt "${#ENVS[@]}" ] || { echo "no dataset for array index $SLURM_ARRAY_TASK_ID (ENVS=${ENVS[*]})"; exit 0; }
    ENVS=("${ENVS[$SLURM_ARRAY_TASK_ID]}")
fi

set -eo pipefail
REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
source "${VENV_PATH:-$REPO_DIR/.venv}/bin/activate"
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
export HDF5_USE_FILE_LOCKING=FALSE
SWAP="--swap"; [ "${NO_SWAP:-0}" = 1 ] && SWAP=""

for env in "${ENVS[@]}"; do
    case "$env" in
        tworoom) H5_REL="tworoom.h5" ;;
        cube)    H5_REL="ogbench/cube_single_expert.h5" ;;
        pusht)   H5_REL="pusht_expert_train.h5" ;;
        scene)   H5_REL="ogbench/scene_play.h5" ;;
        reacher) H5_REL="reacher.h5" ;;
        *) echo "ERROR: unknown dataset '$env' (tworoom cube pusht scene reacher)"; exit 1 ;;
    esac
    H5="$STABLEWM_HOME/datasets/$H5_REL"
    if [ ! -s "$H5" ]; then
        echo "$(date) $env: $H5 not found, skipped"
        continue
    fi
    echo "$(date) $env: $H5 ($(du -h "$H5" | cut -f1)) node=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?}"
    t0=$SECONDS
    python "$REPO_DIR/scripts/rechunk_h5.py" "$H5" --workers "${SLURM_CPUS_PER_TASK:-8}" $SWAP
    echo "$(date) $env: done in $(( (SECONDS - t0) / 60 )) min"
done
