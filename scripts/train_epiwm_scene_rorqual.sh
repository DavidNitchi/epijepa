#!/bin/bash

#SBATCH --job-name=epiwm-scene
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --array=0                  # ARMS x WEIGHTS x SEEDS (see below). Default grid: one task, latent, lambda 0.03
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12         # 6 dataloader workers + main proc; the evaluation steps 50 MuJoCo envs
#SBATCH --mem=64G
#SBATCH --time=16:00:00            # generous; see "Budget". train.py cannot resume, so no --requeue
#SBATCH -o outs/%x-%A_%a.out       # relative to the submit dir; `mkdir -p outs` in the repo root first

# EpiWM on OGBench Scene on DRAC Rorqual. This is scripts/train_epiwm_rorqual.sh with ENV_NAME=scene and Cube's
# resources: same grid variables, same options, same outputs. Scene is the multi-object step up from Cube (one
# cube, a drawer, a window and two buttons that lock them; same arm, same 5-d actions), and it is not one of
# LeWM's environments: there is no released dataset, no published setting and no number of ours to compare with.
# Each task trains with worldmodel/train.py (data=scene, batch 128, 60k steps: Cube's recipe) and then evaluates
# with LeWM's CEM planner and protocol (start at a dataset state, goal = the frame 25 steps later, 50 steps of
# budget) on 50 and 200 starts, plus 200 "non-trivial" starts (see scripts/eval_epiwm_rorqual.sh).
#
# Reading the numbers. The simulator's success test is a conjunction over the cube, both buttons, the drawer and
# the window, each compared with the goal frame's state. In play data most 25-step windows change at most one of
# them and many change none, so the standard sets have a high floor. Measure it once, next to the models:
#   sbatch --time=1:00:00 --export=ALL,ENV_NAME=scene,RUN_NAME=random scripts/eval_epiwm_rorqual.sh
# Other papers' Scene numbers use other datasets, goal samplers and success tests (their random floors range
# from 3% to 52%), so compare arms within this setup only.
#
# One-time setup on a LOGIN node, after `git pull`:
#   bash scripts/setup_rorqual_env.sh               # the Cube environment already has every package Scene needs
#   mkdir -p outs
#   sbatch scripts/collect_scene_rorqual.sh         # records the dataset (see that script; then its merge step)
# Submit from the repo root:
#   # 1. end-to-end check first: 200 training steps, then a 50-start evaluation (dataset, GPU path, MuJoCo
#   #    rendering on the node, the render check, the planner)
#   sbatch --time=1:00:00 --export=ALL,STEPS=200,RUN_TAG=smoke,EVAL_SETS=50,NONTRIVIAL_SETS= scripts/train_epiwm_scene_rorqual.sh
#   # 2. every arm, 3 seeds (sigreg, frame, latent, latent held-out):
#   ENV_NAME=scene bash scripts/launch_comparison.sh
#   # or by hand, e.g. a lambda sweep of the latent score (3 tasks):
#   sbatch --array=0-2 --export=ALL,WEIGHTS="0.03 0.1 0.3" scripts/train_epiwm_scene_rorqual.sh
#   # print the commands without running anything (login node):
#   DRY_RUN=1 bash scripts/train_epiwm_scene_rorqual.sh
#
# lambda: 0.03 is where the latent score did best on Cube (82 / 68 / 64 on 200 starts at 0.03 / 0.1 / 0.3), the
# nearest environment; it has not been tuned on Scene. Pick it on the standard sets and report the non-trivial
# ones (or the reverse), not both on the same starts.
# Budget: 60k steps, as Cube (about 3 h at TwoRoom's 5.5 steps/s; read `it_s` in the log). The dataset is about
# 120 GB; staging it to the node's local disk adds a few minutes up front.
# Runs are named scene_<arm>_s<seed>[_w<lambda>][_ho]; follow them with scripts/sweep_status.sh.

export ENV_NAME=scene
export ARMS="${ARMS:-latent}"
export WEIGHTS="${WEIGHTS:-${WEIGHT:-0.03}}"
REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
source "$REPO_DIR/scripts/train_epiwm_rorqual.sh"
