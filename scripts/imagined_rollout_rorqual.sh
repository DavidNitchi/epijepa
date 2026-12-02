#!/bin/bash

#SBATCH --job-name=epiwm-imagine
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --gpus-per-node=h100:1     # only to be quick; it also runs on CPU in a few minutes
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` first

# Imagined-rollout figures and videos (worldmodel/analysis/imagined_rollout.py): each model is shown 3 real frames
# of a dataset window, then imagines the next 8 planner steps (40 environment steps) from the real actions. The
# imagined latents are made visible as (1) the state read out of them: real path against imagined path, and
# position error in the state's units; (2) images drawn by a small decoder trained per model on real frames;
# (3) the nearest real frame.
#   sbatch scripts/imagined_rollout_rorqual.sh                              # Cube
#   sbatch --export=ALL,ENV_NAME=pusht scripts/imagined_rollout_rorqual.sh
#   sbatch --export=ALL,ENV_NAME=tworoom scripts/imagined_rollout_rorqual.sh
#   # TwoRoom with the scattered-noise distractor, on the models trained with it (SIGReg, frame score, latent
#   # score): the models see noisy frames; read-out, decoder and the "Real" column are noise-free
#   sbatch --export=ALL,ENV_NAME=tworoom,DISTRACTOR=s12 scripts/imagined_rollout_rorqual.sh
# Default models per environment (seed 3072; a missing checkpoint is skipped):
#   our latent score (in-sample scoring) at its best lambda, the authors' released frame-score checkpoint and the
#   official LeWM (SIGReg) checkpoint. The last two come from scripts/check_released_ckpts_rorqual.sh; to fetch
#   them without submitting its evaluation jobs:  DRY_RUN=1 bash scripts/check_released_ckpts_rorqual.sh
#   # any other set: RUNS is a ;-separated list of  Label=run[:checkpoint]
#   sbatch --export=ALL,RUNS="Latent=cube_latent_s3072;Latent held-out=cube_latent_s3072_w0.1_ho" scripts/imagined_rollout_rorqual.sh
# Other knobs: HORIZON (8), CONTEXT (3; 1 = start from a single frame as the planner does), WINDOWS (96 evaluation
# windows: everything shown and measured), FIT_WINDOWS (800 separate windows that fit the read-out and decoder),
# DECODER_STEPS (4000; 0 = no decoder), DECODER_SIZE (96), SHOW (3 windows drawn), SEED (0, which windows).
#
# Output: <repo>/results/imagined_rollout_<env>[_noise<spec>]/rollout_<env>_paths.png, _state_error.png,
# _decoded.mp4/.gif, _decoded_filmstrip.png, _pixel_error.png, the retrieval video/filmstrip, _metrics.json
# (OUT overrides the folder). Copy back with:  scp -r rorqual:epijepa/results/imagined_rollout_cube .
# Takes about ten minutes, most of it reading the fitting windows from $SCRATCH.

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
    if [ -n "${DISTRACTOR:-}" ]; then  # the models trained with this distractor (TwoRoom runs of launch_distractor_tworoom.sh)
        [ "$ENV_NAME" = tworoom ] || { echo "ERROR: the distractor runs exist for tworoom only; pass RUNS for anything else."; exit 1; }
        SPECS=("Latent score=tw_latent_s${SEED_RUN}_w0.1_noise$DISTRACTOR" "Frame score=tw_frame_s${SEED_RUN}_noise$DISTRACTOR"
               "SIGReg=tw_sigreg_s${SEED_RUN}_noise$DISTRACTOR")
    else
        SPECS=("Latent score (ours)=$LATENT" "Frame score (authors)=released_epiwm_$ENV_NAME" "SIGReg (official LeWM)=released_lewm_$ENV_NAME")
        for d in "released_epiwm_$ENV_NAME" "released_lewm_$ENV_NAME"; do
            [ -d "$CK/$d" ] || echo "NOTE: $CK/$d is missing; fetch it with: DRY_RUN=1 bash scripts/check_released_ckpts_rorqual.sh $ENV_NAME"
        done
    fi
fi
OUT="${OUT:-$REPO_DIR/results/imagined_rollout_$ENV_NAME${DISTRACTOR:+_noise$DISTRACTOR}}"

cd "$REPO_DIR/worldmodel"
cmd=(python analysis/imagined_rollout.py --env "$ENV_NAME" --horizon "${HORIZON:-8}" --context "${CONTEXT:-3}"
     --windows "${WINDOWS:-96}" --fit-windows "${FIT_WINDOWS:-800}" --decoder-steps "${DECODER_STEPS:-4000}"
     --decoder-size "${DECODER_SIZE:-96}" --show "${SHOW:-3}" --seed "${SEED:-0}" --out "$OUT" ${H5:+--h5 "$H5"}
     ${DISTRACTOR:+--distractor "$DISTRACTOR"} --runs "${SPECS[@]}")
echo "+ ${cmd[*]}"
if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
