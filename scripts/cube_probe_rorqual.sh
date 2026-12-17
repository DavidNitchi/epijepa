#!/bin/bash

#SBATCH --job-name=epiwm-cube-probe
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --cpus-per-task=16         # CPU by default: NO gpu line, so it starts without waiting for a GPU.
                                   # 3600 frames per model is a few minutes on 16 cores
#SBATCH --mem=32G
#SBATCH --time=1:00:00            # with the cache built (scripts/cube_cache_rorqual.sh): loading takes seconds and a
                                   # model ~5 min (log: [  123.4s] per stage). Building the cache here instead can
                                   # take much longer on a busy scratch: build it first, or raise this
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` first

# What a Cube latent holds and how planning success depends on it (worldmodel/analysis/cube_probe.py):
#   probes          cube position / yaw, effector, gripper, arm joints read out of z (held-out episodes)
#   goal distance   the planner's cost (latent distance to the goal frame) against the cube's and the arm's
#                   physical distance to the goal, plain and PARTIAL (cube given arm, arm given cube)
#   variance        share of the latent's variance explained by cube / arm / cube+arm / +velocities
#   lag curve       how fast the latent moves: squared distance between frames 1, 2, 3, 5, ..., 25 env steps apart
#                   in one trajectory, relative to two random frames; the true state and the pixels for reference
#   success split   the run's LOGGED planning evaluations ($STABLEWM_HOME/<run>/ogb_cube_results.txt, written by
#                   eval_epiwm_rorqual.sh; no planning here) split into "cube in place" / "cube moves" and by how
#                   far it moves, next to the random policy's ($STABLEWM_HOME/random/..., from
#                   `sbatch --export=ALL,ENV_NAME=cube,RUN_NAME=random scripts/eval_epiwm_rorqual.sh`)
#
#   sbatch --export=ALL,RUN=cube_latent_s3072_w0.1 scripts/cube_probe_rorqual.sh        # one checkpoint
#   sbatch --export=ALL,RUN=cube_latent_s3072_w0.1,STEPS=30000 scripts/cube_probe_rorqual.sh   # an earlier one
#   sbatch --export=ALL,RUN=cube_latent_s3072_w0.1:weights_step30000.pt scripts/cube_probe_rorqual.sh   # the same
#     -> results/cube_probe_cube_latent_s3072_w0.1_step30000/ (training saves weights_step<N>.pt every 10k steps)
#   sbatch --export=ALL,RUNS="30k=cube_latent_s3072_w0.1:weights_step30000.pt;60k=cube_latent_s3072_w0.1" ...  # side by side
#   sbatch --export=ALL,RUNS="SIGReg=cube_sigreg_s3072;Latent 0.1=cube_latent_s3072_w0.1" scripts/cube_probe_rorqual.sh
#   sbatch scripts/cube_probe_rorqual.sh     # default: released LeWM, our SIGReg, frame score, latent score (SEED)
# Data: the h5's columns and sampled frames are read through a cache ($STABLEWM_HOME/cache/cube_single_expert/,
# worldmodel/analysis/h5_cache.py). Reading the 102 GB h5 directly is slow and erratic on scratch (88 s to 5120 s
# per small column); build the cache once with scripts/cube_cache_rorqual.sh and queue probes after it:
#   jid=$(sbatch --parsable scripts/cube_cache_rorqual.sh)
#   sbatch --dependency=afterok:$jid --export=ALL,RUN=... scripts/cube_probe_rorqual.sh
# A run that has not been trained is skipped. Models trained with a distractor (woodcube) are shown clean frames
# here: the script does not draw distractors.
# Other knobs: SEED (3072), N_WINDOWS (500 windows x 6 frames), GOALS (50), MLP=1 (also MLP read-outs of the state),
# LAG_WINDOWS (200: windows that also get frames at start + 1, 2, 3 for the lag curve's short lags),
# CACHE_DIR ($STABLEWM_HOME/cache), WORKERS (32 parallel readers when the cache has to be built),
# H5, OUT, DRY_RUN=1 (print the command only).
#
# Output: <repo>/results/cube_probe[_<tag>]/cube_probe_{probe,dist,variance,lag,success}.png, cube_probe_metrics.json,
# cube_probe_data.npz. The job log prints the table. To get them to your laptop:
#   scp -r rorqual:epijepa/results/cube_probe .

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
N_WINDOWS="${N_WINDOWS:-500}"
GOALS="${GOALS:-50}"

if [ -n "${RUNS:-}" ]; then
    IFS=';' read -r -a SPECS <<< "$RUNS"
    OUT="${OUT:-$REPO_DIR/results/cube_probe_custom}"
elif [ -n "${RUN:-}" ]; then
    # RUN=<run>[:<checkpoint file>], or STEPS=<N> for weights_step<N>.pt; no checkpoint = the run's latest.
    # An explicit checkpoint goes into the label and the output folder, so it does not overwrite the latest's.
    R="${RUN%%:*}"; C=""; [ "$R" = "$RUN" ] || C="${RUN#*:}"
    [ -n "$C" ] || [ -z "${STEPS:-}" ] || C="weights_step${STEPS}.pt"
    CL="${C%.pt}"; CL="${CL#weights_}"     # weights_step30000.pt -> step30000
    SPECS=("$R${CL:+ $CL}=$R${C:+:$C}")
    OUT="${OUT:-$REPO_DIR/results/cube_probe_${R}${CL:+_$CL}}"
else
    SPECS=("Released LeWM=released_lewm_cube" "SIGReg=cube_sigreg_s$SEED" "Frame score=cube_frame_s$SEED"
           "Latent score=cube_latent_s${SEED}_w0.1")
    TAG=""; [ "$SEED" = 3072 ] || TAG="_s$SEED"
    OUT="${OUT:-$REPO_DIR/results/cube_probe$TAG}"
fi

cd "$REPO_DIR/worldmodel"
cmd=(python analysis/cube_probe.py --windows "$N_WINDOWS" --goals "$GOALS" --lag-windows "${LAG_WINDOWS:-200}" --workers "${WORKERS:-32}" ${CACHE_DIR:+--cache-dir "$CACHE_DIR"} --out "$OUT" ${H5:+--h5 "$H5"} --runs "${SPECS[@]}")
if [ "${MLP:-0}" = 1 ]; then cmd+=(--mlp-probe); fi
echo "+ ${cmd[*]}"
if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
