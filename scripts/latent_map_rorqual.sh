#!/bin/bash

#SBATCH --job-name=epiwm-latent-map
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --cpus-per-task=16         # CPU by default: NO gpu line, so it starts without waiting for a GPU.
                                   # 8 models x 3000 frames is a few minutes on 16 cores
#SBATCH --mem=32G
#SBATCH --time=1:30:00            # the noise grid takes a few minutes; SET=act encodes each panel up to 3 times
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` first

# "The latent space as a map" figures for TwoRoom (worldmodel/analysis/latent_map.py): random dataset frames are
# encoded by each model and drawn coloured by the agent's true position.
#   sbatch scripts/latent_map_rorqual.sh
#   sbatch --gpus-per-node=h100:1 --cpus-per-task=4 scripts/latent_map_rorqual.sh   # on a GPU instead
# A run that has not been trained leaves its panel empty. For clean SIGReg the script uses our own tw_sigreg_s<seed>
# if it exists and otherwise the official LeWM checkpoint (released_lewm_tworoom, from
# scripts/check_released_ckpts_rorqual.sh), which is the same recipe trained for about 200k steps instead of 30k.
#
# SET=noise (default): one row for the models trained on clean frames, one for the models trained (and here shown)
# with the scattered-noise distractor, one column per regulariser, seed 3072:
#   SIGReg | Frame score (lambda 0.03) | Latent score (lambda 0.1) | Latent score, held-out (lambda 0.1)
#   | Action-centred, held-out (tw_latent_act_s<seed>_w<ACT_W>_ho clean, _w<ACT_W_NOISE>_ho_noise<NOISE> with noise)
#   sbatch --export=ALL,SEED=2 scripts/latent_map_rorqual.sh                 # another seed
#   sbatch --export=ALL,NOISE=28 scripts/latent_map_rorqual.sh               # the corner-patch runs instead
#   sbatch --export=ALL,NOISE=rect2 scripts/latent_map_rorqual.sh            # same layout, the rectangle runs
# latent_act runs (both sets): if the lambda asked for was not trained, the run at the lambda that was is used
# (a NOTE in the log names it; several: the first, set ACT_W / ACT_W_NOISE / ACT_W_RECT to choose). ACT_TAG picks
# a variant, e.g. ACT_TAG=_idm0.1 for the runs with the IDM warm-up.
#
# SET=act: the action-centred score (latent_act, held-out) against the others, with CF-JEPA's sliding rectangles
# (RECT, default rect2; worldmodel/distractor.py, EdgeRects). Three rows:
#   Trained on clean frames            shown clean frames
#   Trained clean, shown rectangles    the same clean checkpoints shown the rectangles: the control. A model that
#                                      never saw them is not expected to ignore them
#   Trained with rectangles            the _noise<RECT> runs, shown the rectangles
# and the columns above plus "Action-centred, held-out": tw_latent_act_s<seed>_w<ACT_W>_ho (clean, ACT_W default
# 0.3) and tw_latent_act_s<seed>_w<ACT_W_RECT>_ho_noise<RECT> (ACT_W_RECT default 1), the best lambdas so far.
# Every panel shown rectangles also gets rect_sens (how far the rectangles alone move a frame in the latent; 0 =
# invariant), clean_shift, and the read-out R^2 of where the rectangles are and which they are, next to the same
# numbers from the pixels: latent_map_distractor.png and the printed table.
#   sbatch --export=ALL,SET=act scripts/latent_map_rorqual.sh
#   sbatch --export=ALL,SET=act,ACT_W_RECT=3 scripts/latent_map_rorqual.sh      # the lambda-3 rectangle run
#   sbatch --export=ALL,SET=act,MLP=1 scripts/latent_map_rorqual.sh             # also MLP read-outs of the rectangles
#   # also a decoder per panel, latent -> frame WITH its rectangles (latent_map_decoded.png, rect_recon /
#   # agent_recon): about 5 minutes per panel on CPU, so on a GPU
#   sbatch --gpus-per-node=h100:1 --cpus-per-task=4 --time=1:00:00 --export=ALL,SET=act,DECODER_STEPS=4000 scripts/latent_map_rorqual.sh
#
# Any other set of panels: RUNS is a ;-separated list of  Row/Column=run[@distractor][:checkpoint]
#   sbatch --export=ALL,RUNS="Lambda 0.03/Latent=tw_latent_s3072;Lambda 0.1/Latent=tw_latent_s3072_w0.1" scripts/latent_map_rorqual.sh
# Other knobs: N (3000 frames), DECODER_STEPS (0 = no decoder), MLP (0), DRY_RUN=1 (print the command only).
#
# Output: <repo>/results/latent_map[_act][_<tag>]/latent_map_{probe,cost,pca}.png, latent_map_distractor.png and
# latent_map_decoded.png when there are rectangles, latent_map_metrics.json and latent_map_data.npz (OUT overrides
# the folder). The job log prints the metrics table. To get the figures to your laptop:
#   scp -r rorqual:epijepa/results/latent_map_act .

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

SET="${SET:-noise}"
SEED="${SEED:-3072}"
NOISE="${NOISE:-s12}"
RECT="${RECT:-rect2}"
ACT_W="${ACT_W:-0.3}"              # lambda of the clean latent_act run
ACT_W_RECT="${ACT_W_RECT:-1}"      # lambda of the latent_act run trained with the rectangles
ACT_W_NOISE="${ACT_W_NOISE:-1}"    # lambda of the latent_act run trained with the noise (SET=noise)
ACT_TAG="${ACT_TAG:-}"             # extra tags of the latent_act runs, e.g. _idm0.1 (the IDM warm-up runs)
N="${N:-3000}"
CK="$STABLEWM_HOME/checkpoints"

# The held-out latent_act run trained with lambda $1 and distractor tag $2 (empty or _noise<spec>). If it was not
# trained, the run with those tags at another lambda instead (the first, with a NOTE listing them all), so a
# latent_act run on any distractor is picked up whatever its lambda. Nothing at all: the panel stays empty.
act_run() {
    local want="tw_latent_act_s${SEED}_w$1_ho$2$ACT_TAG" found=() d
    if [ -d "$CK/$want" ]; then echo "$want"; return; fi
    for d in "$CK"/tw_latent_act_s"${SEED}"_w*_ho"$2$ACT_TAG"; do [ -d "$d" ] && found+=("$(basename "$d")"); done
    if [ ${#found[@]} -eq 0 ]; then echo "$want"; return; fi
    echo "NOTE: no $want; using ${found[0]} (trained: ${found[*]}; choose with ACT_W / ACT_W_NOISE / ACT_W_RECT)" >&2
    echo "${found[0]}"
}

if [ -n "${RUNS:-}" ]; then
    IFS=';' read -r -a SPECS <<< "$RUNS"
    OUT="${OUT:-$REPO_DIR/results/latent_map_custom}"
else
    SIG="tw_sigreg_s$SEED"
    if [ ! -d "$CK/$SIG" ] && [ -d "$CK/released_lewm_tworoom" ]; then
        echo "NOTE: no clean $SIG yet; the clean SIGReg panel uses the official LeWM checkpoint (about 200k steps)."
        SIG="released_lewm_tworoom"
    fi
    case "$SET" in
        noise)
            SPECS=(
                "Trained on clean frames/SIGReg=$SIG"
                "Trained on clean frames/Frame score=tw_frame_s$SEED"
                "Trained on clean frames/Latent score=tw_latent_s${SEED}_w0.1"
                "Trained on clean frames/Latent score, held-out=tw_latent_s${SEED}_w0.1_ho"
                "Trained on clean frames/Action-centred, held-out=$(act_run "$ACT_W" "")"
                "Trained with noise/SIGReg=tw_sigreg_s${SEED}_noise$NOISE@$NOISE"
                "Trained with noise/Frame score=tw_frame_s${SEED}_noise$NOISE@$NOISE"
                "Trained with noise/Latent score=tw_latent_s${SEED}_w0.1_noise$NOISE@$NOISE"
                "Trained with noise/Latent score, held-out=tw_latent_s${SEED}_w0.1_ho_noise$NOISE@$NOISE"
                "Trained with noise/Action-centred, held-out=$(act_run "$ACT_W_NOISE" "_noise$NOISE")@$NOISE"
            )
            TAG=""; [ "$SEED" = 3072 ] || TAG="_s$SEED"; [ "$NOISE" = s12 ] || TAG="${TAG}_noise$NOISE"
            OUT="${OUT:-$REPO_DIR/results/latent_map$TAG}" ;;
        act)
            ACT="Action-centred, held-out"    # its lambda can differ between rows: it is in the checkpoint name
            CLEAN=("SIGReg=$SIG" "Frame score=tw_frame_s$SEED" "Latent score=tw_latent_s${SEED}_w0.1"
                   "Latent score, held-out=tw_latent_s${SEED}_w0.1_ho" "$ACT=$(act_run "$ACT_W" "")")
            RECTS=("SIGReg=tw_sigreg_s${SEED}_noise$RECT" "Frame score=tw_frame_s${SEED}_noise$RECT"
                   "Latent score=tw_latent_s${SEED}_w0.1_noise$RECT" "Latent score, held-out=tw_latent_s${SEED}_w0.1_ho_noise$RECT"
                   "$ACT=$(act_run "$ACT_W_RECT" "_noise$RECT")")
            SPECS=()
            for c in "${CLEAN[@]}"; do SPECS+=("Trained on clean frames/$c"); done
            for c in "${CLEAN[@]}"; do SPECS+=("Trained clean, shown rectangles/$c@$RECT"); done
            for c in "${RECTS[@]}"; do SPECS+=("Trained with rectangles/$c@$RECT"); done
            [ "$ACT_W" = "$ACT_W_RECT" ] || echo "NOTE: the action-centred column is lambda $ACT_W in the clean rows and $ACT_W_RECT in the rectangle row."
            TAG=""; [ "$SEED" = 3072 ] || TAG="_s$SEED"; [ "$RECT" = rect2 ] || TAG="${TAG}_$RECT"
            OUT="${OUT:-$REPO_DIR/results/latent_map_act$TAG}" ;;
        *) echo "ERROR: unknown SET '$SET' (noise act)"; exit 1 ;;
    esac
fi

cd "$REPO_DIR/worldmodel"
cmd=(python analysis/latent_map.py --n "$N" --out "$OUT" --rect-seed "$SEED" --decoder-steps "${DECODER_STEPS:-0}"
     ${H5:+--h5 "$H5"} --runs "${SPECS[@]}")
if [ "${MLP:-0}" = 1 ]; then cmd+=(--mlp-probe); fi
echo "+ ${cmd[*]}"
if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
