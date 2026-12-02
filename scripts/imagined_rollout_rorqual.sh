#!/bin/bash

#SBATCH --job-name=epiwm-imagine
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --gpus-per-node=h100:1     # only to be quick; it also runs on CPU in a few minutes
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` first

# Imagined-rollout video and figures (worldmodel/analysis/imagined_rollout.py): each model is shown 3 real frames
# of a dataset window, then imagines the next 8 planner steps (40 environment steps) from the real actions, and
# every imagined latent is drawn as the nearest real frame.
#   sbatch scripts/imagined_rollout_rorqual.sh                              # Cube
#   sbatch --export=ALL,ENV_NAME=pusht scripts/imagined_rollout_rorqual.sh
#   sbatch --export=ALL,ENV_NAME=tworoom scripts/imagined_rollout_rorqual.sh
# Default models per environment (seed 3072; a missing checkpoint is skipped):
#   our latent score (in-sample scoring) at its best lambda, the authors' released frame-score checkpoint and the
#   official LeWM (SIGReg) checkpoint. The last two come from scripts/check_released_ckpts_rorqual.sh; to fetch
#   them without submitting its evaluation jobs:  DRY_RUN=1 bash scripts/check_released_ckpts_rorqual.sh
#   # any other set: RUNS is a ;-separated list of  Label=run[:checkpoint]
#   sbatch --export=ALL,RUNS="Latent=cube_latent_s3072;Latent held-out=cube_latent_s3072_w0.1_ho" scripts/imagined_rollout_rorqual.sh
# Other knobs: HORIZON (8), CONTEXT (3; 1 = start from a single frame as the planner does), WINDOWS (96, all their
# frames form the retrieval bank), SHOW (3 windows drawn), SEED (0, which windows).
#
# Output: <repo>/results/imagined_rollout_<env>/rollout_<env>.mp4 and .gif, _filmstrip.png, _error.png,
# _metrics.json (OUT overrides the folder). Copy back with:  scp -r rorqual:epijepa/results/imagined_rollout_cube .

# Don't use `-u`: virtualenv/activate scripts reference unbound vars.
set -eo pipefail

REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
source "$VENV_PATH/bin/activate"
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HDF5_USE_FILE_LOCKING=FALSE
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mpl_$$"

ENV_NAME="${ENV_NAME:-cube}"
SEED_RUN="${SEED_RUN:-3072}"
CK="$STABLEWM_HOME/checkpoints"
if [ -n "${RUNS:-}" ]; then
    IFS=';' read -r -a SPECS <<< "$RUNS"
else
    case "$ENV_NAME" in
        cube)    LATENT="cube_latent_s$SEED_RUN" ;;          # lambda 0.03
        pusht)   LATENT="pusht_latent_s${SEED_RUN}_w0.1" ;;
        tworoom) LATENT="tw_latent_s${SEED_RUN}_w0.1" ;;
        *) echo "ERROR: unknown ENV_NAME '$ENV_NAME' (cube pusht tworoom)"; exit 1 ;;
    esac
    SPECS=("Latent score (ours)=$LATENT" "Frame score (authors)=released_epiwm_$ENV_NAME" "SIGReg (official LeWM)=released_lewm_$ENV_NAME")
    for d in "released_epiwm_$ENV_NAME" "released_lewm_$ENV_NAME"; do
        [ -d "$CK/$d" ] || echo "NOTE: $CK/$d is missing; fetch it with: DRY_RUN=1 bash scripts/check_released_ckpts_rorqual.sh $ENV_NAME"
    done
fi
OUT="${OUT:-$REPO_DIR/results/imagined_rollout_$ENV_NAME}"

cd "$REPO_DIR/worldmodel"
cmd=(python analysis/imagined_rollout.py --env "$ENV_NAME" --horizon "${HORIZON:-8}" --context "${CONTEXT:-3}"
     --windows "${WINDOWS:-96}" --show "${SHOW:-3}" --seed "${SEED:-0}" --out "$OUT" ${H5:+--h5 "$H5"} --runs "${SPECS[@]}")
echo "+ ${cmd[*]}"
if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
