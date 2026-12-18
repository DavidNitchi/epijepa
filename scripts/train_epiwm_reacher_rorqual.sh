#!/bin/bash

#SBATCH --job-name=epiwm-reacher
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --array=0                  # ARMS x WEIGHTS x SEEDS (see below). Default grid: one task, latent_act, lambda 1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12         # 6 dataloader workers + main proc; the evaluation steps 50 MuJoCo envs
#SBATCH --mem=64G
#SBATCH --time=16:00:00            # generous; see "Budget". train.py cannot resume, so no --requeue
#SBATCH -o outs/%x-%A_%a.out       # relative to the submit dir; `mkdir -p outs` in the repo root first

# EpiWM on Reacher (DeepMind Control reacher, LeWM's dataset) on DRAC Rorqual. This is
# scripts/train_epiwm_rorqual.sh with ENV_NAME=reacher: same grid variables, same options, same outputs. Each task
# trains with worldmodel/train.py (data=dmc, batch 128, 60k steps) and then evaluates with LeWM's CEM planner on 50
# and 200 starts (config/eval/reacher.yaml: reach the joint angles of the dataset frame 25 steps ahead, both
# within 0.05 rad, in 50 steps).
#
# Why this environment: it is where the published distractor numbers leave the most room. CF-JEPA's Table III
# (arXiv:2610.00727), success with N = 2 sliding rectangles and without:
#                    LeWM (SIGReg)   SMWM (inverse dynamics)   CF-JEPA
#   no distractors       0.86               0.66                0.61
#   N = 2                0.07               0.10                0.48
# The rectangles are DISTRACTOR=rect2 (worldmodel/distractor.py, EdgeRects); here they are drawn under the arm,
# which reaches into the 49-px band along the edges in half of the dataset's frames.
#
# Three things about this dataset and simulator, all checked on the first 320 episodes of the released file:
#   * The data are 10,000 episodes of 201 frames with uniformly random actions (no dependence on the state, none
#     on the previous action), which is exactly what the action-centred score (ARMS=latent_act) assumes.
#   * Under the MuJoCo this repo pins (3.14) the simulator draws the arena floor in one colour, where every dataset
#     frame shows it as four alternating quadrants. eval.py corrects that (CheckedWorld.match_dataset_rendering)
#     and then checks, at the start of every evaluation, that simulator frames reproduce the dataset's
#     (eval.render_check in reacher.yaml; the log line "render check: ..." reports the difference, about 3 grey
#     levels with software rendering, 20 without the fix). If that check fails on the cluster's GPU renderer the
#     evaluation stops instead of reporting a success rate that means something else.
#   * The dataset renders no target; the goal is given to the planner as an image only.
#
# One-time setup on a LOGIN node, after `git pull` (the environment already has dm_control):
#   bash scripts/download_lewm_data_rorqual.sh reacher   # 23.8 GB download -> 98.9 GB $SCRATCH/stablewm/datasets/reacher.h5
#   mkdir -p outs
# Submit from the repo root:
#   # 1. end-to-end check first: 200 training steps, then a 50-start evaluation (dataset, GPU path, simulator,
#   #    render check, planner). Read the "render check" line in the log before submitting the rest.
#   sbatch --time=1:00:00 --export=ALL,STEPS=200,RUN_TAG=smoke,EVAL_SETS=50,HELDOUT=1 scripts/train_epiwm_reacher_rorqual.sh
#   # 2. the action-centred score, held-out, lambda sweep, with and without rectangles
#   #    (ENV_NAME=reacher bash scripts/launch_background_fixes.sh submits exactly these two lines)
#   sbatch --array=0-2 --export=ALL,HELDOUT=1,WEIGHTS="0.3 1 3" scripts/train_epiwm_reacher_rorqual.sh
#   sbatch --array=0-2 --export=ALL,HELDOUT=1,WEIGHTS="0.3 1 3",DISTRACTOR=rect2 scripts/train_epiwm_reacher_rorqual.sh
#   # 2b. rect2 collapses latent_act onto the rectangles (erank ~2). The IDM warm-up (IDM_FRAC=0.1, runs _idm0.1)
#   #     did not help: its head never left the action mean (idm = 1.00), so no gradient reached the encoder. Next:
#   #     a SIGReg warm-up (does the score hold an arm that is already in the latent?) and a small SIGReg floor
#   #     (train.py "Warm-up and floor"). Every run here logs probe_r2, the R^2 of a detached linear probe of the
#   #     latent onto the fingertip position (PROBE=finger_pos by default; PROBE= turns it off): is the arm in it?
#   sbatch --array=0-1 --export=ALL,HELDOUT=1,WEIGHTS="1 3",WARM_REG=sigreg,WARM_FRAC=0.1,DISTRACTOR=rect2 scripts/train_epiwm_reacher_rorqual.sh
#   sbatch --export=ALL,HELDOUT=1,WEIGHTS=1,SIGFLOOR=0.003,DISTRACTOR=rect2 scripts/train_epiwm_reacher_rorqual.sh
#   sbatch --export=ALL,HELDOUT=1,WEIGHTS=1,SIGFLOOR=0.01,DISTRACTOR=rect2 scripts/train_epiwm_reacher_rorqual.sh
#   sbatch --export=ALL,HELDOUT=1,WEIGHTS=1,SIGFLOOR=0.003 scripts/train_epiwm_reacher_rorqual.sh     # clean control
#   # 2c. The SIGReg warm-up (_sigwarm0.1) kept erank ~45 but never put the arm in the latent (probe_r2 ~ 0 for all
#   #     6000 steps): the rectangles fill the budget, and every latent-space score can hold the arm but not create
#   #     it (worldmodel/docs/reacher_collapse.md). pixel_act scores the same action-centred features against a
#   #     FIXED target, the frozen CNN's view of the frame change, so its gradient does not vanish without the arm.
#   #     First, on the login node (minutes; is there a pose-averaged action effect, and does the pose add to it?):
#   #       python worldmodel/analysis/pixel_act_check.py --out pixact.json
#   #     then pixel_act as the score (lambda 1 and 3), and as a 20% warm-up before latent_act; px_ratio is logged
#   #     in the warm-up run, probe_r2 in all of them (read both at 3-5k steps, and after the switch at 12k).
#   #     RESULT (outs/pixact-29038121.json): negative, so these three were NOT run. The 2x2-pooled CNN barely sees
#   #     the arm (clean: 0.014 bits with the full arm state), and on rect2 the arm earns nothing and pulls no
#   #     harder than a control. What is left: docs/reacher_collapse.md section 6, starting with the SIGReg
#   #     baseline on rect2 below (it logs probe_r2: does anything self-supervised ever encode the arm?).
#   sbatch --array=0-1 --export=ALL,ARMS=pixel_act,HELDOUT=1,WEIGHTS="1 3",DISTRACTOR=rect2 scripts/train_epiwm_reacher_rorqual.sh
#   sbatch --export=ALL,HELDOUT=1,WEIGHTS=1,WARM_REG=pixel_act,WARM_FRAC=0.2,DISTRACTOR=rect2 scripts/train_epiwm_reacher_rorqual.sh
#   sbatch --export=ALL,ARMS=pixel_act,HELDOUT=1,WEIGHTS=1 scripts/train_epiwm_reacher_rorqual.sh    # clean control
#   # 3. the SIGReg baseline (LeWM), the like-for-like check on the 0.86 and 0.07 above
#   sbatch --export=ALL,ARMS=sigreg scripts/train_epiwm_reacher_rorqual.sh
#   sbatch --export=ALL,ARMS=sigreg,DISTRACTOR=rect2 scripts/train_epiwm_reacher_rorqual.sh
#   # the random-policy floor (no checkpoint), and the commands without running anything:
#   sbatch --time=1:00:00 --export=ALL,ENV_NAME=reacher,RUN_NAME=random scripts/eval_epiwm_rorqual.sh
#   DRY_RUN=1 bash scripts/train_epiwm_reacher_rorqual.sh
#
# Budget: 60k steps, as Cube (both datasets have 2.01M frames, so this is about 4.5 epochs; CF-JEPA trains 10,
# about 130,000 steps: STEPS=130000 RUN_TAG=e10). TwoRoom ran at 5.5 steps/s on an H100, which would make 60k
# steps about 3 h; read `it_s` in the log after a few minutes. Staging the 99 GB dataset to the node's local
# disk adds several minutes up front. Runs are named reacher_<arm>_s<seed>[_w<lambda>][_ho][_noiserect2]; follow
# them with scripts/sweep_status.sh, and the table is  python3 scripts/results_table.py --n 200

export ENV_NAME=reacher
export ARMS="${ARMS:-latent_act}"
export WEIGHTS="${WEIGHTS:-${WEIGHT:-1}}"
export PROBE="${PROBE-finger_pos}"   # is the arm in the latent? (probe_r2 in the log); PROBE= (empty) turns it off
REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
source "$REPO_DIR/scripts/train_epiwm_rorqual.sh"
