#!/bin/bash

#SBATCH --job-name=epiwm-cube-policy
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --cpus-per-task=8          # CPU only: closed-form ridge fits on the dataset's state columns, no frames, no model
#SBATCH --mem=32G
#SBATCH --time=1:00:00            # expected: minutes (12 fits of ~1 s, plus reading ~8 columns whole);
                                   # the log times every read and fit: lower this once one confirms it
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` first

# How much of the expert's action is a function of the state in cube_single_expert (worldmodel/analysis/
# cube_policy_check.py). latent_act centres its features with the batch's OTHER actions, which removes only the part
# of the outcome that does not depend on the action if actions vary independently of the state. This reports the
# held-out R^2 of the action block (the 5 x 5 the score sees) from one frame's state, from two frames, from the full
# state with velocities, and with the previous action block. A property of the data, not of a model: run it once.
#
#   sbatch scripts/cube_policy_check_rorqual.sh
# Knobs: H5, N (60000 frames), WIDTH (512 random features), OUT_NAME (cube_policy), CACHE_DIR, WORKERS (32), DRY_RUN=1.
# The columns come from the cache scripts/cube_cache_rorqual.sh builds (built here if missing, which can be slow).
#
# Output: <repo>/results/<OUT_NAME>.json, and the table in the job log.

# Don't use `-u`: virtualenv/activate scripts reference unbound vars.
set -eo pipefail

REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
source "$VENV_PATH/bin/activate"
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
export HDF5_USE_FILE_LOCKING=FALSE
CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS"

cd "$REPO_DIR/worldmodel"
cmd=(python analysis/cube_policy_check.py --n "${N:-60000}" --width "${WIDTH:-512}"
     --out "$REPO_DIR/results/${OUT_NAME:-cube_policy}.json" ${H5:+--h5 "$H5"}
     --workers "${WORKERS:-32}" ${CACHE_DIR:+--cache-dir "$CACHE_DIR"})
echo "+ ${cmd[*]}"
if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
