#!/bin/bash

#SBATCH --job-name=smwm-train
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --array=0                  # one task per entry of SEEDS
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16         # SMWM's loader decodes all 10 frames of a 2-frame window (no strided read)
#SBATCH --mem=64G
#SBATCH --time=24:00:00            # NOT timed here: 10 epochs over the whole file. Lightning's progress line shows
                                   # it/s. SMWM's train.py cannot resume, so no --requeue
#SBATCH -o outs/%x-%A_%a.out       # relative to the submit dir; `mkdir -p outs` in the repo root first

# SMWM (github.com/petr-ivashkov/sensorimotor-world-model) as a baseline on DRAC Rorqual: SMWM's own train.py, in
# SMWM's own environment, on this repo's dataset files and, optionally, this repo's distractors; then the run is
# imported as a checkpoint of this repo and evaluated by scripts/eval_epiwm_rorqual.sh like any other run.
# No SMWM file is changed (worldmodel/smwm/: train_smwm.py, reference.py, import_ckpt.py, adapter.py).
#
# One-time setup on a LOGIN node:
#   git clone https://github.com/petr-ivashkov/sensorimotor-world-model ~/sensorimotor-world-model   # next to this repo
#   (cd ~/sensorimotor-world-model && git checkout b6f6ec2)
#   bash scripts/setup_smwm_rorqual.sh                   # SMWM's venv: its locked versions, only what training imports
#   bash scripts/download_lewm_data_rorqual.sh cube      # the dataset, as for this repo's own runs
# Submit from the repo root:
#   sbatch --export=ALL,ENV_NAME=cube scripts/train_smwm_rorqual.sh                        # -> run smwm_cube_s0
#   sbatch --export=ALL,ENV_NAME=cube,DISTRACTOR=woodcube scripts/train_smwm_rorqual.sh    # -> smwm_cube_s0_noisewoodcube
#   sbatch --export=ALL,ENV_NAME=reacher,DISTRACTOR=rect2 scripts/train_smwm_rorqual.sh
#   sbatch --array=0-2 --export=ALL,ENV_NAME=tworoom,DISTRACTOR=28,SEEDS="0 1 2" scripts/train_smwm_rorqual.sh
#   # end-to-end check first (staging, a few training steps, import, a 50-start evaluation):
#   sbatch --time=1:00:00 --export=ALL,ENV_NAME=tworoom,RUN_TAG=smoke,EVAL_SETS=50 scripts/train_smwm_rorqual.sh \
#       trainer.max_epochs=1 +trainer.limit_train_batches=200
#   DRY_RUN=1 bash scripts/train_smwm_rorqual.sh        # print the commands only (login node)
# Arguments after the script name are passed to SMWM's train.py (hydra overrides of planning/config/train.yaml).
#
# ENV_NAME    cube, reacher, tworoom, pusht (SMWM has no data config for scene)
# METHOD      smwm (default), sigreg, forward_only: SMWM's three methods that share one model class
# SEEDS       SMWM's training seeds (default "0"; the paper uses 0-4). Also seeds the per-episode distractors
# DISTRACTOR  as in train_epiwm_rorqual.sh: 28, s12, wood (-> woodcube / woodreacher on cube / reacher), rect<N>; applied in training AND
#             in the evaluation. 0 = off
# STALE, STALE_CELLS   this repo's stale-noise training augmentation. SMWM's windows are 2 frames, this repo's 4,
#             and "unchanged within the window" depends on that: with SMWM it hides more
# RUN_EVAL=0  train and import only
#
# Data: SMWM reads <name>_train.h5 and <name>_eval.h5 (its own 90/10 episode split). Here both are links to this
# repo's full file, so SMWM trains on every episode, as this repo's models do, and its action statistics are the
# full file's, as in this repo's evaluation. SMWM's logged validation loss is then on training data.
# SMWM's recipe is kept: 10 epochs, batch 256, 2-frame windows, lr 1e-4 (planning/config/train/base.yaml).
#
# Where things land:
#   $SCRATCH/stablewm/smwm_runs/<run>/            SMWM's run: config.yaml, checkpoints/last.ckpt, weights.pt, reference.pt
#   $SCRATCH/stablewm/checkpoints/<run>/          the import: config.json + weights.pt (what eval and the probes load)
#   $SCRATCH/stablewm/<run>/<env>_results.txt     the evaluation, as for every run
# A task whose import exists only evaluates; a finished run that was not imported is imported; an unfinished run
# directory is moved aside (<run>.unfinished.<time>) and training starts over.

ENV_NAME="${ENV_NAME:-cube}"
case "$ENV_NAME" in
    cube)    DATA_CFG=ogbcube; NAME=cube_single_expert; H5_REL="ogbench/cube_single_expert.h5"; PREFIX=cube ;;
    reacher) DATA_CFG=reacher; NAME=reacher;            H5_REL="reacher.h5";                    PREFIX=reacher ;;
    tworoom) DATA_CFG=tworoom; NAME=tworoom;            H5_REL="tworoom.h5";                    PREFIX=tw ;;
    pusht)   DATA_CFG=pusht;   NAME=pusht_expert;       H5_REL="pusht_expert_train.h5";         PREFIX=pusht ;;
    *) echo "ERROR: unknown ENV_NAME '$ENV_NAME' (cube reacher tworoom pusht; SMWM has no data config for scene)"; exit 1 ;;
esac
METHOD="${METHOD:-smwm}"
case "$METHOD" in
    smwm) M_TAG=smwm ;;
    sigreg|forward_only) M_TAG="smwm-$METHOD" ;;
    *) echo "ERROR: METHOD '$METHOD' is not supported (smwm sigreg forward_only): SMWM's dino_wm and pldm are other model classes"; exit 1 ;;
esac
SEEDS=(${SEEDS:-0})
IDX=${SLURM_ARRAY_TASK_ID:-0}
if [ "$IDX" -ge "${#SEEDS[@]}" ]; then
    echo "Array index $IDX >= number of seeds ${#SEEDS[@]}; nothing to do."
    exit 0
fi
SEED=${SEEDS[$IDX]}
DISTRACTOR="${DISTRACTOR:-0}"
if [ "$DISTRACTOR" = wood ]; then  # as train_epiwm_rorqual.sh: the background mask is per environment
    case "$ENV_NAME" in
        cube|reacher) DISTRACTOR="wood$ENV_NAME" ;;
    esac
fi
STALE="${STALE:-0}"
STALE_CELLS="${STALE_CELLS:-1}"
N_TAG=""; D_ARGS=()
if [ "$DISTRACTOR" != 0 ]; then N_TAG="_noise$DISTRACTOR"; D_ARGS+=("+distractor=$DISTRACTOR"); fi
S_TAG=""
if [ "$STALE" != 0 ]; then
    S_TAG="_stale$STALE"; if [ "$STALE_CELLS" != 1 ]; then S_TAG="${S_TAG}c$STALE_CELLS"; fi
    D_ARGS+=("+stale_noise=$STALE" "+stale_cells=$STALE_CELLS")
fi
RUN_NAME="${M_TAG}_${PREFIX}_s${SEED}${N_TAG}${S_TAG}${RUN_TAG:+_$RUN_TAG}"
NUM_WORKERS="${NUM_WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-8} > 2 ? ${SLURM_CPUS_PER_TASK:-8} - 2 : 1 ))}"

echo "$(date) env=$ENV_NAME method=$METHOD seed=$SEED distractor=$DISTRACTOR stale=$STALE run=$RUN_NAME"

# Don't use `-u`: virtualenv/activate scripts reference unbound vars.
set -eo pipefail

run() {  # echo the command; skip it under DRY_RUN=1
    echo "+ $*"
    if [ "${DRY_RUN:-0}" != 1 ]; then "$@"; fi
}

# --- Environments: this repo's venv (import, evaluation) and SMWM's (training) --
REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
export SMWM_DIR="${SMWM_DIR:-$(dirname "$REPO_DIR")/sensorimotor-world-model}"
SMWM_VENV="${SMWM_VENV:-$SMWM_DIR/.venv}"
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HDF5_USE_FILE_LOCKING=FALSE   # Lustre does not support the locks HDF5 takes by default
if [ ! -f "$SMWM_DIR/planning/train.py" ] || [ ! -x "$SMWM_VENV/bin/python" ]; then
    echo "ERROR: no SMWM clone with its venv at $SMWM_DIR (see 'One-time setup' at the top of this script; or set SMWM_DIR / SMWM_VENV)."
    exit 1
fi
mkdir -p "$STABLEWM_HOME/checkpoints"

# --- Check the simulator before spending GPU hours (as train_epiwm_rorqual.sh) --
RUN_EVAL="${RUN_EVAL:-1}"
if [ "$RUN_EVAL" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
    if ! ENV_NAME="$ENV_NAME" PREFLIGHT_ONLY=1 bash "$REPO_DIR/scripts/eval_epiwm_rorqual.sh"; then
        echo "$(date) WARNING: environment check failed (see above). Training will run; the evaluation is SKIPPED."
        RUN_EVAL=0
    fi
fi

# --- Dataset: stage to node-local NVMe, link under SMWM's two names -------------
SRC_H5="$STABLEWM_HOME/datasets/$H5_REL"
if [ ! -s "$SRC_H5" ] && [ "${DRY_RUN:-0}" != 1 ]; then
    echo "ERROR: $SRC_H5 not found. Run 'bash scripts/download_lewm_data_rorqual.sh $ENV_NAME' on a login node first."
    exit 1
fi
if [[ "$DISTRACTOR" == wood* ]] && [ ! -s "${EPIWM_WOOD_DIR:-$STABLEWM_HOME/assets/wood}/wood_texture.png" ]; then
    echo "ERROR: DISTRACTOR=$DISTRACTOR needs the wood assets. Run 'bash scripts/download_wood_assets_rorqual.sh' on a login node first."
    exit 1
fi
if [[ "$DISTRACTOR" == rect* ]] && [ "$ENV_NAME" = scene ]; then
    echo "ERROR: DISTRACTOR=$DISTRACTOR (sliding rectangles) is set up for tworoom, reacher, cube and pusht, not scene (worldmodel/distractor.py, RECT_ENVS)."
    exit 1
fi
if [[ "$DISTRACTOR" == wood* ]] && [ "$ENV_NAME" = scene ]; then
    echo "ERROR: DISTRACTOR=$DISTRACTOR: scene has no static-background mask (worldmodel/distractor.py, EpisodeWood)."
    exit 1
fi
if [[ "$DISTRACTOR" == rect* ]] && [ "$ENV_NAME" = cube ] && [ ! -s "${EPIWM_WOOD_DIR:-$STABLEWM_HOME/assets/wood}/cube_static_background.npy" ]; then
    echo "ERROR: DISTRACTOR=$DISTRACTOR on cube needs the wood assets (its static background). Run 'bash scripts/download_wood_assets_rorqual.sh' on a login node first."
    exit 1
fi
export DATA_ROOT="$STABLEWM_HOME"    # root holding datasets/<file>; the eval script reads it too
if [ "${DRY_RUN:-0}" != 1 ] && [ -n "${SLURM_TMPDIR:-}" ] && [ ! -s "$STABLEWM_HOME/checkpoints/$RUN_NAME/weights.pt" ]; then
    need_kb=$(du -k "$SRC_H5" | cut -f1 || true)
    avail_kb=$(df -Pk "$SLURM_TMPDIR" 2>/dev/null | awk 'NR==2 {print $4}' || true)
    if [[ "$need_kb" =~ ^[0-9]+$ ]] && [[ "$avail_kb" =~ ^[0-9]+$ ]] \
       && [ "$avail_kb" -gt "$(( need_kb + need_kb / 10 ))" ]; then
        t0=$SECONDS
        mkdir -p "$(dirname "$SLURM_TMPDIR/stablewm/datasets/$H5_REL")"
        if cp "$SRC_H5" "$SLURM_TMPDIR/stablewm/datasets/$H5_REL"; then
            export DATA_ROOT="$SLURM_TMPDIR/stablewm"
            echo "$(date) staged dataset to $DATA_ROOT in $(( SECONDS - t0 ))s"
        else
            echo "$(date) WARNING: staging copy failed; reading from $STABLEWM_HOME"
            rm -f "$SLURM_TMPDIR/stablewm/datasets/$H5_REL"
        fi
    else
        echo "$(date) not enough room in \$SLURM_TMPDIR (need ${need_kb:-?}K, free ${avail_kb:-?}K); reading from $STABLEWM_HOME"
    fi
else
    echo "$(date) not staging (DRY_RUN, no \$SLURM_TMPDIR, or nothing left to train); reading from $STABLEWM_HOME"
fi
LINK_DIR="${SLURM_TMPDIR:-$STABLEWM_HOME}/smwm_data/$ENV_NAME"
run mkdir -p "$LINK_DIR"
for split in train eval; do
    run ln -sfn "$DATA_ROOT/datasets/$H5_REL" "$LINK_DIR/${NAME}_${split}.h5"
done

# --- Train (SMWM's venv, in a subshell so nothing of it reaches the evaluation) -
RUNS_ROOT="${SMWM_RUNS:-$STABLEWM_HOME/smwm_runs}"
RUN_DIR="$RUNS_ROOT/$RUN_NAME"
SMWM_PY="$REPO_DIR/worldmodel/smwm"
if [ -s "$STABLEWM_HOME/checkpoints/$RUN_NAME/weights.pt" ]; then
    echo "$(date) $STABLEWM_HOME/checkpoints/$RUN_NAME/weights.pt exists; skipping training and import."
else
    (
        source "$SMWM_VENV/bin/activate"
        export EXTERNAL_DATA_ROOT="$LINK_DIR" RUNS_ROOT
        # reference.py succeeds only on a finished run (it also writes weights.pt and the outputs the import is checked against)
        if [ -d "$RUN_DIR" ] && ! run python "$SMWM_PY/reference.py" "$RUN_DIR"; then
            echo "$(date) $RUN_DIR is not a finished run; moving it aside and training from scratch."
            mv "$RUN_DIR" "$RUN_DIR.unfinished.$(date +%s)"
        fi
        if [ ! -d "$RUN_DIR" ]; then
            run python "$SMWM_PY/train_smwm.py" "data=$DATA_CFG" "method=$METHOD" "seed=$SEED" "subdir=$RUN_NAME" \
                "num_workers=$NUM_WORKERS" trainer.devices=1 "${D_ARGS[@]}" "$@"
            run python "$SMWM_PY/reference.py" "$RUN_DIR"
        fi
    )
    # --- Import as a checkpoint of this repo (this repo's venv) -----------------
    source "$VENV_PATH/bin/activate"
    cd "$REPO_DIR/worldmodel"
    run python smwm/import_ckpt.py "$RUN_DIR" --name "$RUN_NAME"
fi

# --- Evaluate (same GPU, same staged dataset, same distractor) ------------------
if [ "$RUN_EVAL" = 1 ]; then
    ENV_NAME="$ENV_NAME" RUN_NAME="$RUN_NAME" CKPT_FILE=weights.pt DISTRACTOR="$DISTRACTOR" bash "$REPO_DIR/scripts/eval_epiwm_rorqual.sh"
fi
echo "$(date) $RUN_NAME finished."
