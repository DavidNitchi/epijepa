#!/bin/bash

#SBATCH --job-name=epiwm-pusht
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --array=0                  # ARMS x WEIGHTS x SEEDS (see below). Default grid: one task, latent, lambda 0.1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8          # 6 dataloader workers (config num_workers) + main proc
#SBATCH --mem=48G
#SBATCH --time=14:00:00            # generous; see "Budget". train.py cannot resume, so no --requeue
#SBATCH -o outs/%x-%A_%a.out       # relative to the submit dir; `mkdir -p outs` in the repo root first

# EpiWM on Push-T (LeWM's dataset) on DRAC Rorqual. This is scripts/train_epiwm_rorqual.sh with ENV_NAME=pusht:
# same grid variables, same options, same outputs. Each task trains with worldmodel/train.py at the repo's
# Push-T settings (data=pusht, batch 128, 60k steps) and then evaluates with LeWM's CEM planner on 50 and 200
# starts. Push-T is a 2-D pymunk scene drawn off-screen: no MuJoCo or GPU rendering is involved.
#
# The published frame score uses lambda = 0.1 here, and it and SIGReg are tied on Push-T (paper-50 / n=200:
# 92 / 89.3 over 3 seeds against 89 / 87.3 over 2), so expect "no regression", not a gap. The repo's own lambda
# sweep found the frame score under-regularised below 0.1 on Push-T (0.05 -> 81.5 on n=200).
#
# One-time setup on a LOGIN node, after `git pull` (the environment from the Cube setup already has everything):
#   bash scripts/download_lewm_data_rorqual.sh pusht   # 13 GB download -> 46 GB $SCRATCH/stablewm/datasets/pusht_expert_train.h5
#   mkdir -p outs
# Submit from the repo root:
#   # 1. end-to-end check first: 200 training steps, then a 50-start evaluation (dataset, GPU path, simulator, planner)
#   sbatch --time=1:00:00 --export=ALL,STEPS=200,RUN_TAG=smoke,EVAL_SETS=50 scripts/train_epiwm_pusht_rorqual.sh
#   # 2. the latent score with held-out scoring at the lambda that worked on TwoRoom and Cube, and one above
#   sbatch --array=0-1 --export=ALL,HELDOUT=1,WEIGHTS="0.1 0.3" scripts/train_epiwm_pusht_rorqual.sh
#   # 3. the latent score with in-sample scoring (its best lambda was 0.1 on TwoRoom and 0.03 on Cube)
#   sbatch --array=0-1 --export=ALL,WEIGHTS="0.03 0.1" scripts/train_epiwm_pusht_rorqual.sh
#   # the in-sample latent score with a 2-hidden-layer random MLP reservoir (default is 1); the RUN_TAG keeps it
#   # from reusing the depth-1 run's checkpoint -> run pusht_latent_s3072_w0.1_mlp2
#   sbatch --export=ALL,WEIGHTS="0.1",RUN_TAG=mlp2 scripts/train_epiwm_pusht_rorqual.sh loss.epi.latent_depth=2
#   # more seeds of one setting, or our own frame-score control at the published lambda:
#   sbatch --array=0-1 --export=ALL,HELDOUT=1,WEIGHTS="0.1",SEEDS="2 3" scripts/train_epiwm_pusht_rorqual.sh
#   sbatch --export=ALL,ARMS="frame",WEIGHTS="0.1" scripts/train_epiwm_pusht_rorqual.sh
#   # print the commands without running anything (login node):
#   DRY_RUN=1 bash scripts/train_epiwm_pusht_rorqual.sh
#
# Budget: 60k steps. TwoRoom ran at 5.5 steps/s on an H100, which would make this about 3 h; read `it_s` in
# the log after a few minutes (60000 / it_s seconds). Staging the 46 GB dataset to the node's local disk adds
# a few minutes up front. Runs are named pusht_<arm>_s<seed>[_w<lambda>][_ho]; follow them with
# scripts/sweep_status.sh.

export ENV_NAME=pusht
export ARMS="${ARMS:-latent}"
export WEIGHTS="${WEIGHTS:-${WEIGHT:-0.1}}"
REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
source "$REPO_DIR/scripts/train_epiwm_rorqual.sh"
