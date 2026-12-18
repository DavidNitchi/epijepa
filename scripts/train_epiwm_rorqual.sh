#!/bin/bash

#SBATCH --job-name=epiwm-tworoom
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --array=0-1                # ARMS x SEEDS, arm-major (see below). Default grid:
                                   # 0 = frame (EpiWM as published, the control), 1 = latent
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8          # 6 dataloader workers (config num_workers) + main proc
#SBATCH --mem=48G
#SBATCH --time=12:00:00            # generous; see "Budget". train.py cannot resume, so no --requeue
#SBATCH -o outs/%x-%A_%a.out       # relative to the submit dir; run `mkdir -p outs` in the repo root once
                                   # before the first submit or SLURM cannot open the log and the job dies

# EpiWM on TwoRoom (LeWM's cheapest environment) on DRAC Rorqual: one array task = one (arm, seed), trained
# with worldmodel/train.py at the repo's published TwoRoom settings (batch 128, 30k steps, lambda 0.03,
# config/train/lewm.yaml otherwise) and then evaluated with LeWM's CEM planner (scripts/eval_epiwm_rorqual.sh).
#
# Arms (what the epiplexity score's ridge readout predicts from what; see config/train/lewm.yaml):
#   frame         random CNN features of x_t        -> z_t            EpiWM as published: the control
#   latent        random MLP features of (z_t, a_t) -> z_{t+1}        the latent-dynamics score
#   latent_delta  random MLP features of (z_t, a_t) -> z_{t+1} - z_t
#   latent_skip   random MLP features of (z_t, a_t) -> z_{t+1} - z_{t-1}   static content cancels in the target
#   latent_act    action-centred features of (z_t, a_t) -> z_{t+1} - z_t   only what the action changes is paid;
#                 run it with HELDOUT=1 (in-sample it pays for anything that varies)
#   latent_act_cond  latent_act's features minus their conditional mean given z_t (ridge on a frozen random MLP
#                 of z_t): the same score without assuming actions independent of the state (expert data). HELDOUT=1
#   latent_inv    random MLP features of (z_t, z_{t+1}) -> a_t       inverse dynamics: the action is the fixed target,
#                 at most frameskip * action_dim directions are paid. HELDOUT=1
#   next          random CNN features of x_{t+1}    -> z_t
#   sigreg        LeWM's own regulariser (model=sigreg, weight 0.09)
#
# One-time setup on a LOGIN node (compute nodes have no internet):
#   cd $HOME/epijepa
#   bash scripts/setup_rorqual_env.sh          # uv venv at .venv + CPU smoke test
#   bash scripts/download_tworoom_rorqual.sh   # $SCRATCH/stablewm/datasets/tworoom.h5 (12.8 GB)
#   mkdir -p outs
# Submit from the repo root:
#   sbatch scripts/train_epiwm_rorqual.sh                              # frame + latent, seed 3072
#   sbatch --array=0-5 --export=ALL,SEEDS="3072 2 3" scripts/train_epiwm_rorqual.sh       # 2 arms x 3 seeds
#   sbatch --array=0-3 --export=ALL,ARMS="frame latent latent_delta sigreg" scripts/train_epiwm_rorqual.sh
#   # lambda sweep: the grid is ARMS x WEIGHTS x SEEDS, so 2 arms x 4 lambdas = 8 tasks. Runs are named
#   # tw_<arm>_s<seed>_w<lambda> (no suffix at the default 0.03); follow them with scripts/sweep_status.sh
#   sbatch --array=0-7 --export=ALL,ARMS="latent latent_delta",WEIGHTS="0.1 0.3 1 3" scripts/train_epiwm_rorqual.sh
#   # 200-step end-to-end check of the GPU path before spending real hours (no eval):
#   sbatch --time=0:30:00 --export=ALL,STEPS=200,RUN_TAG=smoke,RUN_EVAL=0 scripts/train_epiwm_rorqual.sh
#   # print the commands for task 1 without running anything (works on a login node):
#   DRY_RUN=1 SLURM_ARRAY_TASK_ID=1 bash scripts/train_epiwm_rorqual.sh
#   # held-out (cross-fitted) scoring, loss.epi.heldout=true: HELDOUT=1 adds it and tags the runs _ho, e.g. the
#   # same four lambdas as the in-sample latent sweep (which scored 99 / 80 / 92.5 / 62.5 on 200 starts):
#   sbatch --array=0-3 --export=ALL,HELDOUT=1,ARMS="latent",WEIGHTS="0.1 0.3 1 3" scripts/train_epiwm_rorqual.sh
#   # deeper latent reservoir: LATENT_DEPTH=2 gives the random MLP two hidden layers instead of one
#   # (loss.epi.latent_depth=2, latent arms only) and tags the runs _mlp2, e.g. the in-sample best (lambda 0.1):
#   sbatch --export=ALL,LATENT_DEPTH=2,ARMS="latent",WEIGHTS="0.1" scripts/train_epiwm_rorqual.sh
# Extra key=value overrides after the script name pass straight through to train.py, e.g.
#   sbatch --export=ALL,RUN_TAG=detach scripts/train_epiwm_rorqual.sh loss.epi.detach_inputs=true
# Overrides do not change the run name, and a run whose final checkpoint exists is not retrained: give such
# runs a RUN_TAG, as above, or they will silently reuse the untagged run's checkpoint.
#   # noise distractor, in training and in the evaluation that follows: DISTRACTOR=28 draws a 28-px corner patch
#   # of random colours on every frame, DISTRACTOR=s12 noises 12 randomly placed 14-px cells per frame (never the
#   # agent). Runs are tagged _noise28 / _noises12. The four-arm comparison is one command:
#   #   [DISTRACTOR=s12] bash scripts/launch_distractor_tworoom.sh
#   sbatch --array=0-1 --export=ALL,DISTRACTOR=28,ARMS="sigreg frame" scripts/train_epiwm_rorqual.sh
#   # static background, in training and in the evaluation that follows: DISTRACTOR=wood shows one wood crop per
#   # episode wherever a frame shows background, the same in every frame of the episode (worldmodel/distractor.py,
#   # EpisodeWood). What counts as background depends on the environment, so on Cube and Reacher DISTRACTOR=wood
#   # is turned into woodcube / woodreacher (their static-background masks); TwoRoom and Push-T use near-white.
#   # Runs are tagged _noisewood / _noisewoodcube / _noisewoodreacher. Not on Scene (no background mask). Needs
#   # scripts/download_wood_assets_rorqual.sh once; the comparison of all arms is
#   #   BACKGROUND=wood bash scripts/launch_comparison.sh
#   sbatch --array=0-1 --export=ALL,DISTRACTOR=wood,ARMS="sigreg latent",WEIGHTS=0.1 scripts/train_epiwm_rorqual.sh
#   # the two fixes for the static background, each on its own (scripts/launch_background_fixes.sh submits both):
#   # the skip-frame target is an arm,
#   sbatch --array=0-3 --export=ALL,DISTRACTOR=wood,ARMS=latent_skip,WEIGHTS="0.03 0.1 0.3 1" scripts/train_epiwm_rorqual.sh
#   # and STALE=<p> is a training augmentation for any arm (train.py stale_noise=<p>): on each frame, with
#   # probability p, everything that did not change within the window is filled with per-frame noise. Runs are
#   # tagged _stale<p>; the evaluation that follows is unchanged (clean wood frames). STALE_CELLS=<f> noises that
#   # fraction of the unchanged 14-px cells instead of all of them (tag _stale<p>c<f>).
#   sbatch --export=ALL,DISTRACTOR=wood,STALE=0.5,ARMS=latent,WEIGHTS=0.1 scripts/train_epiwm_rorqual.sh
#   # moving distractors, in training and in the evaluation that follows: DISTRACTOR=rect2 is CF-JEPA's protocol,
#   # two coloured rectangles per episode sliding along the frame edges (worldmodel/distractor.py, EdgeRects;
#   # TwoRoom, Reacher, Cube, Push-T; rect<N> for N of them). Cube's rule for what stays in front of them uses the
#   # wood assets (scripts/download_wood_assets_rorqual.sh). Runs are tagged _noiserect2. All baselines:
#   #   BACKGROUND=rect2 bash scripts/launch_comparison.sh
#   sbatch --array=0-3 --export=ALL,DISTRACTOR=rect2,HELDOUT=1,ARMS=latent_act,WEIGHTS="0.1 0.3 1 3" scripts/train_epiwm_rorqual.sh
#   # warm-up and floor (any epi arm, any env; meant for latent_act; train.py "Warm-up and floor"):
#   #   WARM_REG=idm|sigreg|pixel_act WARM_FRAC=<f> [WARM_W=<w>]  the first f of the steps use pred + w * idm,
#   #                pred + w * SIGReg or pred - w * S_pixel_act / S0_px
#   #                instead of the score, then the score (loss.warmup.*; w defaults: idm 1, sigreg 0.09). Tagged
#   #                _idm<f> / _sigwarm<f> / _pxwarm<f>, plus w<w> if w is not the default. IDM_FRAC=<f> = WARM_REG=idm WARM_FRAC=<f>
#   #   SIGFLOOR=<w>  + w * SIGReg at every epi step (loss.epi.sigreg_floor). Tagged _sigfloor<w>
#   #   PROBE=<col>   linear probe of the detached latent onto a dataset column, logged as probe_r2 (and an idm probe).
#   #                Diagnostic only, no tag. The Reacher wrapper sets PROBE=finger_pos
#   sbatch --array=0-3 --export=ALL,DISTRACTOR=rect2,HELDOUT=1,WARM_REG=sigreg,WARM_FRAC=0.1,ARMS=latent_act,WEIGHTS="0.3 1" scripts/train_epiwm_rorqual.sh
#   sbatch --export=ALL,DISTRACTOR=rect2,HELDOUT=1,SIGFLOOR=0.003,ARMS=latent_act,WEIGHTS=1 scripts/train_epiwm_rorqual.sh
#   # state-dependent (expert) actions: latent_act against its conditionally centred version (train.py "Epi-act-cond"),
#   # e.g. on Cube; CHI_WIDTH=<w> sets chi's width (default 64, runs tagged _chi<w>); chi_r2 is logged
#   sbatch --array=0-1 --export=ALL,HELDOUT=1,ARMS="latent_act latent_act_cond",WEIGHTS=1 scripts/train_epiwm_cube_rorqual.sh
#
# Other environments: ENV_NAME selects the dataset, train/eval config, step budget and run-name prefix
# (tworoom: 30k steps, runs tw_*; cube, pusht and scene: 60k steps, runs cube_*, pusht_* and scene_*). Use the
# wrappers, which carry the right job name and resources: scripts/train_epiwm_{cube,pusht,scene}_rorqual.sh.
# Scene has no released dataset: scripts/collect_scene_rorqual.sh records it first.
#
# Budget: the repo reports ~5 h for TwoRoom's 30k steps on a GPU shared four ways; a dedicated H100 should be
# well under that, but it has not been timed here. train.py logs `it_s` every 200 steps: after a minute,
# 30000 / it_s seconds is the training time. A task that hits the limit starts over when resubmitted
# (train.py has no resume), so if it_s says it will not fit, cancel and resubmit with a longer --time.
#
# Where things land:
#   $SCRATCH/stablewm/checkpoints/<run>/weights_step<N>.pt + config.json   (every 10k steps and at the end)
#   $SCRATCH/stablewm/<run>/tworoom_results.txt + episode_*.mp4            (written by eval.py)
#   <repo>/worldmodel/runs/<run>/train_log.json + config.yaml              (loss, epi_ratio, erank, val)
#   <repo>/outs/tworoom_success.tsv                                        (one line per evaluation)
# A task whose final checkpoint already exists skips training and only evaluates.

# --- environment ---------------------------------------------------------------
ENV_NAME="${ENV_NAME:-tworoom}"
case "$ENV_NAME" in
    tworoom) DATA_CFG=tworoom; H5_REL="tworoom.h5";                    PREFIX=tw;   DEFAULT_STEPS=30000 ;;
    cube)    DATA_CFG=ogb;     H5_REL="ogbench/cube_single_expert.h5"; PREFIX=cube; DEFAULT_STEPS=60000 ;;
    pusht)   DATA_CFG=pusht;   H5_REL="pusht_expert_train.h5";         PREFIX=pusht; DEFAULT_STEPS=60000 ;;
    scene)   DATA_CFG=scene;   H5_REL="ogbench/scene_play.h5";         PREFIX=scene; DEFAULT_STEPS=60000 ;;
    reacher) DATA_CFG=dmc;     H5_REL="reacher.h5";                    PREFIX=reacher; DEFAULT_STEPS=60000 ;;
    *) echo "ERROR: unknown ENV_NAME '$ENV_NAME' (tworoom cube pusht scene reacher)"; exit 1 ;;
esac

# --- grid: task -> (arm, lambda, seed), arm-major then lambda ------------------
ARMS=(${ARMS:-frame latent})
WEIGHTS=(${WEIGHTS:-${WEIGHT:-0.03}})   # lambda(s) for the epi arms: loss = pred - lambda * S / S0. 0.03 is the
                                   # repo's TwoRoom value, tuned for the frame score. S0 differs between
                                   # scores (frame 257, latent 519 on TwoRoom), so compare arms on lambda / S0.
SEEDS=(${SEEDS:-3072})             # 3072 is LeWM's default; the repo's other seeds are 2 and 3
STEPS="${STEPS:-$DEFAULT_STEPS}"   # the cosine schedule spans max_steps, so this is part of the recipe
NUM_WORKERS="${NUM_WORKERS:-6}"
IDX=${SLURM_ARRAY_TASK_ID:-0}
NTASKS=$(( ${#ARMS[@]} * ${#WEIGHTS[@]} * ${#SEEDS[@]} ))
if [ "$IDX" -ge "$NTASKS" ]; then
    echo "Array index $IDX >= grid size $NTASKS; nothing to do."
    exit 0
fi
ARM=${ARMS[$((IDX / (${#WEIGHTS[@]} * ${#SEEDS[@]})))]}
WEIGHT=${WEIGHTS[$(((IDX / ${#SEEDS[@]}) % ${#WEIGHTS[@]}))]}
SEED=${SEEDS[$((IDX % ${#SEEDS[@]}))]}
W_TAG=""; if [ "$WEIGHT" != 0.03 ] && [ "$ARM" != sigreg ]; then W_TAG="_w$WEIGHT"; fi
H_TAG=""; if [ "${HELDOUT:-0}" = 1 ] && [ "$ARM" != sigreg ]; then H_TAG="_ho"; fi
DISTRACTOR="${DISTRACTOR:-0}"      # in train and eval. Per-frame noise: 28 = corner patch (px), s12 = 12 scattered cells
                                   # (s12 keeps off red pixels, TwoRoom's agent: prefer 28 elsewhere).
                                   # Static per-episode background: wood (-> woodcube / woodreacher on Cube / Reacher).
                                   # Moving rectangles (CF-JEPA; TwoRoom, Reacher, Cube, Push-T): rect2, rect<N>. 0 = off
if [ "$DISTRACTOR" = wood ]; then  # the background mask is per environment (worldmodel/distractor.py, EpisodeWood)
    case "$ENV_NAME" in
        cube|reacher) DISTRACTOR="wood$ENV_NAME" ;;
    esac
fi
N_TAG=""; if [ "$DISTRACTOR" != 0 ]; then N_TAG="_noise$DISTRACTOR"; fi
LATENT_DEPTH="${LATENT_DEPTH:-1}"  # hidden layers in the latent arms' random MLP reservoir (loss.epi.latent_depth)
D_TAG=""; if [ "$LATENT_DEPTH" != 1 ] && [[ "$ARM" == latent* || "$ARM" == pixel_act ]]; then D_TAG="_mlp$LATENT_DEPTH"; fi
STALE="${STALE:-0}"                # training only (any arm): probability, per frame, of noising everything that did not
                                   # change within the window (train.py stale_noise). 0 = off
STALE_CELLS="${STALE_CELLS:-1}"    # ... and the fraction of the unchanged 14-px cells noised on such a frame
S_TAG=""
if [ "$STALE" != 0 ]; then
    S_TAG="_stale$STALE"; if [ "$STALE_CELLS" != 1 ]; then S_TAG="${S_TAG}c$STALE_CELLS"; fi
fi
WARM_REG="${WARM_REG:-idm}"        # epi arms: the warm-up's anti-collapse term, idm, sigreg or pixel_act (loss.warmup.reg)
WARM_FRAC="${WARM_FRAC:-${IDM_FRAC:-0}}"  # ... fraction of the steps it runs for (loss.warmup.frac). 0 = off
WARM_W="${WARM_W:-${IDM_W:-0}}"    # ... its weight (loss.warmup.weight); 0 = the default (idm 1, sigreg 0.09)
I_TAG=""
if [ "$WARM_FRAC" != 0 ] && [ "$ARM" != sigreg ]; then
    case "$WARM_REG" in
        idm)    I_TAG="_idm$WARM_FRAC";    DEF_W=1 ;;
        sigreg) I_TAG="_sigwarm$WARM_FRAC"; DEF_W=0.09 ;;
        pixel_act) I_TAG="_pxwarm$WARM_FRAC"; DEF_W=1 ;;
        *) echo "ERROR: unknown WARM_REG '$WARM_REG' (idm sigreg pixel_act)"; exit 1 ;;
    esac
    if [ "$WARM_W" != 0 ] && [ "$WARM_W" != "$DEF_W" ]; then I_TAG="${I_TAG}w$WARM_W"; fi
fi
SIGFLOOR="${SIGFLOOR:-0}"          # epi arms: constant SIGReg weight in the epi loss (loss.epi.sigreg_floor). 0 = off
F_TAG=""; if [ "$SIGFLOOR" != 0 ] && [ "$ARM" != sigreg ]; then F_TAG="_sigfloor$SIGFLOOR"; fi
CHI_WIDTH="${CHI_WIDTH:-}"         # latent_act_cond: width of chi(z_t) (loss.epi.chi_width); empty = config's 64. Tag _chi<w>
C_TAG=""; if [ -n "$CHI_WIDTH" ] && [ "$ARM" = latent_act_cond ]; then C_TAG="_chi$CHI_WIDTH"; fi
PROBE="${PROBE:-}"                 # any arm: dataset column for the detached linear probe (train.py probe=). Diagnostic, no tag
RUN_NAME="${PREFIX}_${ARM}_s${SEED}${W_TAG}${H_TAG}${N_TAG}${S_TAG}${I_TAG}${F_TAG}${D_TAG}${C_TAG}${RUN_TAG:+_$RUN_TAG}"
case "$ARM" in
    sigreg) ARM_ARGS=(model=sigreg loss.reg=sigreg) ;;
    frame|next|latent|latent_delta|latent_skip|latent_act|latent_act_cond|latent_inv|pixel_act)
        ARM_ARGS=(model=epi loss.reg=epi "loss.epi.target=$ARM" "loss.epi.weight=$WEIGHT") ;;
    *) echo "ERROR: unknown arm '$ARM' (frame next latent latent_delta latent_skip latent_act latent_act_cond latent_inv pixel_act sigreg)"; exit 1 ;;
esac
if [ -n "$H_TAG" ]; then ARM_ARGS+=(loss.epi.heldout=true); fi
if [ -n "$N_TAG" ]; then ARM_ARGS+=("distractor=$DISTRACTOR"); fi
if [ -n "$S_TAG" ]; then ARM_ARGS+=("stale_noise=$STALE" "stale_cells=$STALE_CELLS"); fi
if [ -n "$D_TAG" ]; then ARM_ARGS+=("loss.epi.latent_depth=$LATENT_DEPTH"); fi
if [ -n "$I_TAG" ]; then ARM_ARGS+=("loss.warmup.reg=$WARM_REG" "loss.warmup.frac=$WARM_FRAC" "loss.warmup.weight=$WARM_W"); fi
if [ -n "$F_TAG" ]; then ARM_ARGS+=("loss.epi.sigreg_floor=$SIGFLOOR"); fi
if [ -n "$C_TAG" ]; then ARM_ARGS+=("loss.epi.chi_width=$CHI_WIDTH"); fi
if [ -n "$PROBE" ]; then ARM_ARGS+=("probe=$PROBE"); fi

echo "$(date) env=$ENV_NAME task=$IDX arm=$ARM lambda=$WEIGHT seed=$SEED steps=$STEPS warmup=$WARM_REG:$WARM_FRAC sigfloor=$SIGFLOOR probe=${PROBE:-none} run=$RUN_NAME"

# Don't use `-u`: virtualenv/activate scripts reference unbound vars.
set -eo pipefail

run() {  # echo the command; skip it under DRY_RUN=1
    echo "+ $*"
    if [ "${DRY_RUN:-0}" != 1 ]; then "$@"; fi
}

# --- Environment (uv venv built by scripts/setup_rorqual_env.sh) ---------------
# Activate directly; no `module load python/cuda` (uv ships its own Python and the torch wheel its own CUDA).
REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
source "$VENV_PATH/bin/activate"

# stable-worldmodel keeps datasets/ and checkpoints/ under STABLEWM_HOME; keep it on $SCRATCH.
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
# Compute nodes have no internet: nothing is fetched (the ViT is built from its config), make that explicit.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HDF5_USE_FILE_LOCKING=FALSE   # Lustre does not support the locks HDF5 takes by default
mkdir -p "$STABLEWM_HOME/checkpoints"

# --- Check the simulator before spending GPU hours ------------------------------
# The evaluation at the end needs the environment to build and render on this node (Cube renders with MuJoCo
# on the GPU). Check it now: a failure is reported in the first minute, training still runs, and the
# checkpoint can be evaluated later with scripts/eval_epiwm_rorqual.sh once rendering works.
RUN_EVAL="${RUN_EVAL:-1}"
if [ "$RUN_EVAL" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
    if ! ENV_NAME="$ENV_NAME" PREFLIGHT_ONLY=1 bash "$REPO_DIR/scripts/eval_epiwm_rorqual.sh"; then
        echo "$(date) WARNING: environment check failed (see above). Training will run; the evaluation is SKIPPED."
        RUN_EVAL=0
    fi
fi

# --- Stage the dataset to node-local NVMe ($SLURM_TMPDIR) ----------------------
# Training does random reads over the HDF5 (12.8 GB TwoRoom, 46 GB Push-T, 99 GB Reacher, 102 GB Cube) from 6 workers; those are slow and
# jittery on Lustre. The copy is one sequential read. Falls back to $SCRATCH if there is no room or it fails.
H5_NAME="$H5_REL"
SRC_H5="$STABLEWM_HOME/datasets/$H5_NAME"
if [ ! -s "$SRC_H5" ]; then
    if [ "$ENV_NAME" = scene ]; then
        echo "ERROR: $SRC_H5 not found. Scene has no released dataset: record it with scripts/collect_scene_rorqual.sh first."
    else
        echo "ERROR: $SRC_H5 not found. Run 'bash scripts/download_lewm_data_rorqual.sh $ENV_NAME' on a login node first."
    fi
    exit 1
fi
if [[ "$DISTRACTOR" == wood* ]] && [ ! -s "${EPIWM_WOOD_DIR:-$STABLEWM_HOME/assets/wood}/wood_texture.png" ]; then
    echo "ERROR: DISTRACTOR=$DISTRACTOR needs the wood assets. Run 'bash scripts/download_wood_assets_rorqual.sh' on a login node first."
    exit 1
fi
if [[ "$DISTRACTOR" == rect* ]] && [ "$ENV_NAME" = scene ]; then
    echo "ERROR: DISTRACTOR=$DISTRACTOR (sliding rectangles) is set up for tworoom, reacher, cube and pusht, not scene: what stays in front of the rectangles is defined per environment (worldmodel/distractor.py, RECT_ENVS)."
    exit 1
fi
if [[ "$DISTRACTOR" == wood* ]] && [ "$ENV_NAME" = scene ]; then
    echo "ERROR: DISTRACTOR=$DISTRACTOR: scene has no static-background mask (worldmodel/distractor.py, EpisodeWood)."
    exit 1
fi
if [[ "$DISTRACTOR" == rect* ]] && [ "$ENV_NAME" = cube ] && [ ! -s "${EPIWM_WOOD_DIR:-$STABLEWM_HOME/assets/wood}/cube_static_background.npy" ]; then
    echo "ERROR: DISTRACTOR=$DISTRACTOR on cube keeps whatever is not the static background in front of the rectangles: run 'bash scripts/download_wood_assets_rorqual.sh' on a login node first."
    exit 1
fi
export DATA_ROOT="$STABLEWM_HOME"    # root holding datasets/<file>; the eval script reads it too
if [ "${DRY_RUN:-0}" != 1 ] && [ -n "${SLURM_TMPDIR:-}" ]; then
    need_kb=$(du -k "$SRC_H5" | cut -f1 || true)
    avail_kb=$(df -Pk "$SLURM_TMPDIR" 2>/dev/null | awk 'NR==2 {print $4}' || true)
    if [[ "$need_kb" =~ ^[0-9]+$ ]] && [[ "$avail_kb" =~ ^[0-9]+$ ]] \
       && [ "$avail_kb" -gt "$(( need_kb + need_kb / 10 ))" ]; then
        t0=$SECONDS
        mkdir -p "$(dirname "$SLURM_TMPDIR/stablewm/datasets/$H5_NAME")"
        if cp "$SRC_H5" "$SLURM_TMPDIR/stablewm/datasets/$H5_NAME"; then
            export DATA_ROOT="$SLURM_TMPDIR/stablewm"
            echo "$(date) staged dataset to $DATA_ROOT in $(( SECONDS - t0 ))s"
        else
            echo "$(date) WARNING: staging copy failed; reading from $STABLEWM_HOME"
            rm -f "$SLURM_TMPDIR/stablewm/datasets/$H5_NAME"
        fi
    else
        echo "$(date) not enough room in \$SLURM_TMPDIR (need ${need_kb:-?}K, free ${avail_kb:-?}K); reading from $STABLEWM_HOME"
    fi
else
    echo "$(date) not staging (DRY_RUN or no \$SLURM_TMPDIR); reading from $STABLEWM_HOME"
fi

# --- Train ---------------------------------------------------------------------
cd "$REPO_DIR/worldmodel"
FINAL_CKPT="$STABLEWM_HOME/checkpoints/$RUN_NAME/weights_step${STEPS}.pt"
if [ -s "$FINAL_CKPT" ]; then
    echo "$(date) $FINAL_CKPT exists; skipping training."
else
    # data.dataset.name as an absolute path makes train.py read the staged copy; checkpoints still go to
    # $STABLEWM_HOME/checkpoints/<run_name>.
    run python train.py "data=$DATA_CFG" "${ARM_ARGS[@]}" \
        max_steps="$STEPS" seed="$SEED" run_name="$RUN_NAME" num_workers="$NUM_WORKERS" \
        "data.dataset.name=$DATA_ROOT/datasets/$H5_NAME" \
        "$@"
fi

# --- Evaluate (same GPU, same staged dataset) ----------------------------------
if [ "$RUN_EVAL" = 1 ]; then
    ENV_NAME="$ENV_NAME" RUN_NAME="$RUN_NAME" STEPS="$STEPS" DISTRACTOR="$DISTRACTOR" bash "$REPO_DIR/scripts/eval_epiwm_rorqual.sh"
fi
echo "$(date) $RUN_NAME finished."
