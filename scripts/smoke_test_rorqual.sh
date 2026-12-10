#!/bin/bash

#SBATCH --job-name=epiwm-smoke
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --cpus-per-task=8          # CPU only: no GPU is requested or needed
#SBATCH --mem=32G
#SBATCH --time=1:30:00
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` in the repo root first

# On a CPU compute node instead of the login node, where thread limits make these crawl:
#   1. worldmodel/smoke_test.py                    (no data)
#   2. worldmodel/analysis/pixel_act_check.py      (reads $STABLEWM_HOME/datasets/reacher.h5)
# Submit from the repo root, after scripts/setup_rorqual_env.sh has built the venv:
#   mkdir -p outs && sbatch scripts/smoke_test_rorqual.sh
#   sbatch --export=ALL,PIXACT=0 scripts/smoke_test_rorqual.sh                # smoke test only
#   sbatch --export=ALL,SMOKE=0 scripts/smoke_test_rorqual.sh --pairs 6144    # pixel_act check only; args go to it
# The smoke test ends with "smoke test passed"; the pixel_act numbers go to outs/pixact-<jobid>.json.

SMOKE="${SMOKE:-1}"
PIXACT="${PIXACT:-1}"

set -eo pipefail
REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
export STABLEWM_HOME="${STABLEWM_HOME:-${SCRATCH:-$REPO_DIR}/stablewm}"
mkdir -p "$STABLEWM_HOME" "$REPO_DIR/outs"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export HDF5_USE_FILE_LOCKING=FALSE
export CUDA_VISIBLE_DEVICES=""
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
PY="$VENV_PATH/bin/python"

echo "$(date) node=$(hostname) threads=$THREADS"
if [ "$SMOKE" = 1 ]; then
    t0=$SECONDS
    "$PY" "$REPO_DIR/worldmodel/smoke_test.py"
    MUJOCO_GL=disable "$PY" -c "import stable_worldmodel, stable_worldmodel.envs.ogbench.cube_env; print('cube environment imports OK')"
    echo "$(date) smoke test done in $(( SECONDS - t0 ))s"
fi

if [ "$PIXACT" = 1 ]; then
    H5="$STABLEWM_HOME/datasets/reacher.h5"
    [ -s "$H5" ] || { echo "ERROR: $H5 not found (bash scripts/download_lewm_data_rorqual.sh reacher, or pass --h5)"; exit 1; }
    t0=$SECONDS
    echo; echo "############ pixel_act check ############"
    "$PY" "$REPO_DIR/worldmodel/analysis/pixel_act_check.py" --h5 "$H5" \
        --out "$REPO_DIR/outs/pixact-${SLURM_JOB_ID:-local}.json" "$@"
    echo "$(date) pixel_act check done in $(( SECONDS - t0 ))s"
fi
