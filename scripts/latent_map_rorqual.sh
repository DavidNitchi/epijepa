#!/bin/bash

#SBATCH --job-name=epiwm-latent-map
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --cpus-per-task=16         # CPU by default: NO gpu line, so it starts without waiting for a GPU.
                                   # 8 models x 3000 frames is a few minutes on 16 cores
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` first

# "The latent space as a map" figures for TwoRoom (worldmodel/analysis/latent_map.py): random dataset frames are
# encoded by each model and drawn coloured by the agent's true position.
#   sbatch scripts/latent_map_rorqual.sh
#   sbatch --gpus-per-node=h100:1 --cpus-per-task=4 scripts/latent_map_rorqual.sh   # on a GPU instead
# Default grid: one row for the models trained on clean frames, one for the models trained (and here shown) with
# the scattered-noise distractor, one column per regulariser, seed 3072:
#   SIGReg | Frame score (lambda 0.03) | Latent score (lambda 0.1) | Latent score, held-out (lambda 0.1)
# A run that has not been trained leaves its panel empty. For clean SIGReg the script uses our own tw_sigreg_s<seed>
# if it exists and otherwise the official LeWM checkpoint (released_lewm_tworoom, from
# scripts/check_released_ckpts_rorqual.sh), which is the same recipe trained for about 200k steps instead of 30k.
#   sbatch --export=ALL,SEED=2 scripts/latent_map_rorqual.sh                 # another seed
#   sbatch --export=ALL,NOISE=28 scripts/latent_map_rorqual.sh               # the corner-patch runs instead
#   # any other set of panels: RUNS is a ;-separated list of  Row/Column=run[@distractor][:checkpoint]
#   sbatch --export=ALL,RUNS="Lambda 0.03/Latent=tw_latent_s3072;Lambda 0.1/Latent=tw_latent_s3072_w0.1" scripts/latent_map_rorqual.sh
#
# Output: <repo>/results/latent_map[_<tag>]/latent_map_{probe,cost,pca}.png, latent_map_metrics.json and
# latent_map_data.npz (OUT overrides the folder). The job log prints the metrics table. To get the figures to
# your laptop:  scp -r rorqual:epijepa/results/latent_map .

# Don't use `-u`: virtualenv/activate scripts reference unbound vars.
set -eo pipefail

REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
source "$VENV_PATH/bin/activate"
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HDF5_USE_FILE_LOCKING=FALSE
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mpl_$$"
# CPU threads: without this PyTorch counts every core of the node, not the ones this job was given, and crawls.
CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS"

SEED="${SEED:-3072}"
NOISE="${NOISE:-s12}"
N="${N:-3000}"
CK="$STABLEWM_HOME/checkpoints"

if [ -n "${RUNS:-}" ]; then
    IFS=';' read -r -a SPECS <<< "$RUNS"
    OUT="${OUT:-$REPO_DIR/results/latent_map_custom}"
else
    SIG="tw_sigreg_s$SEED"
    if [ ! -d "$CK/$SIG" ] && [ -d "$CK/released_lewm_tworoom" ]; then
        echo "NOTE: no clean $SIG yet; the clean SIGReg panel uses the official LeWM checkpoint (about 200k steps)."
        SIG="released_lewm_tworoom"
    fi
    SPECS=(
        "Trained on clean frames/SIGReg=$SIG"
        "Trained on clean frames/Frame score=tw_frame_s$SEED"
        "Trained on clean frames/Latent score=tw_latent_s${SEED}_w0.1"
        "Trained on clean frames/Latent score, held-out=tw_latent_s${SEED}_w0.1_ho"
        "Trained with noise/SIGReg=tw_sigreg_s${SEED}_noise$NOISE@$NOISE"
        "Trained with noise/Frame score=tw_frame_s${SEED}_noise$NOISE@$NOISE"
        "Trained with noise/Latent score=tw_latent_s${SEED}_w0.1_noise$NOISE@$NOISE"
        "Trained with noise/Latent score, held-out=tw_latent_s${SEED}_w0.1_ho_noise$NOISE@$NOISE"
    )
    TAG=""; [ "$SEED" = 3072 ] || TAG="_s$SEED"; [ "$NOISE" = s12 ] || TAG="${TAG}_noise$NOISE"
    OUT="${OUT:-$REPO_DIR/results/latent_map$TAG}"
fi

cd "$REPO_DIR/worldmodel"
cmd=(python analysis/latent_map.py --n "$N" --out "$OUT" ${H5:+--h5 "$H5"} --runs "${SPECS[@]}")
echo "+ ${cmd[*]}"
if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
