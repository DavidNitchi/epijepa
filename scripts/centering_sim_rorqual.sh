#!/bin/bash

#SBATCH --job-name=epiwm-centering-sim
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --gpus-per-node=h100:1     # small float64 ridge fits on 384-row batches: a GPU makes the full grid minutes
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` first

# Synthetic test of latent_act's action centring against centring on the state (worldmodel/analysis/centering_sim.py).
# latent_act subtracts the mean of the features over the batch's actions, the right baseline only if actions ignore
# the state; epiplexity.state_centred subtracts the features' conditional mean given z_t (ridge on a second frozen
# feature map chi(z)). A linear-Gaussian world with an action-driven agent, a predictable self-moving distractor,
# static content and noise, under a policy whose dependence on the state is swept (rho; rho^2 ~ R^2(a | state)).
# Runs the whole grid once per latent code (linear, tanh). A property of the score, not of a model: no data needed.
#
#   sbatch scripts/centering_sim_rorqual.sh
#   sbatch --export=ALL,POLICY_ON=agent,DRIFT=0.2,OUT_NAME=centering_sim_agentpol scripts/centering_sim_rorqual.sh
# Knobs: CODES ("linear tanh"), POLICY_ON (both | agent | distractor), DRIFT (0), SEEDS (64 batches per cell),
#        OUT_NAME (centering_sim), DRY_RUN=1. Extra arguments go to the script ("$@").
#
# Output: <repo>/results/<OUT_NAME>_<code>.json and .png (score vs rho per arm), and the tables in the job log.

# Don't use `-u`: virtualenv/activate scripts reference unbound vars.
set -eo pipefail

REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
source "$VENV_PATH/bin/activate"
CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS"

cd "$REPO_DIR"
mkdir -p results
for code in ${CODES:-linear tanh}; do
    cmd=(python worldmodel/analysis/centering_sim.py --code "$code" --policy_on "${POLICY_ON:-both}"
         --drift "${DRIFT:-0}" --seeds "${SEEDS:-64}" --out "results/${OUT_NAME:-centering_sim}_${code}.json" "$@")
    echo "+ ${cmd[*]}"
    if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
done
