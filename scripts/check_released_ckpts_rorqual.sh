#!/bin/bash

# Evaluation parity check: fetch the authors' released checkpoints and evaluate them with OUR evaluation setup
# (scripts/eval_epiwm_rorqual.sh). The scores they measured for exactly these files are published, so any
# difference is a difference between the two evaluation pipelines (or GPU numerics), not between models.
# Run on a LOGIN node from the repo root (downloads need internet; the evaluations are submitted as jobs):
#   bash scripts/check_released_ckpts_rorqual.sh                  # tworoom pusht cube
#   bash scripts/check_released_ckpts_rorqual.sh tworoom          # one environment (two jobs of a few minutes)
#   EVAL_SETS="50 200 500" bash scripts/check_released_ckpts_rorqual.sh tworoom
#   DRY_RUN=1 bash scripts/check_released_ckpts_rorqual.sh        # fetch, but only print the sbatch commands
#
# Two checkpoints per environment, each 72 MB:
#   released_epiwm_<env>   basilboy/epiwm/<env>: the EpiWM (frame score) seed with the best n=500 score
#   released_lewm_<env>    quentinll/lewm-<env>: LeWM's official checkpoint (SIGReg, about 200k steps). It was saved
#                          with transformers 4, so its ViT keys are renamed with worldmodel/convert_hf4_ckpt.py.
# What the authors measured for these files with the same eval.py, CEM planner and start sets
# (paper-50 / n=200 / n=500; from the model card of basilboy/epiwm):
#                   released_epiwm          released_lewm
#   tworoom         100 / 100  / 100.0      86 / 85.0 / 82.8
#   pusht            90 / 90.0 /  89.0      96 / 83.5 / 84.6
#   cube             74 / 75.5 /  72.4      68 / 63.0 / 66.0
# One episode is 2 points on the 50-start set and 0.5 on the 200-start set. Results land in
# outs/<env>_success.tsv (runs released_*) and in the job logs outs/epiwm-eval-<jobid>.out.

set -eo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
STABLEWM_HOME="${STABLEWM_HOME:-${SCRATCH:-$PWD}/stablewm}"
EVAL_SETS="${EVAL_SETS:-50 200}"
ENVS=("$@"); [ "${#ENVS[@]}" -gt 0 ] || ENVS=(tworoom pusht cube)
HF="${HF_BASE:-https://huggingface.co}"

[ -x "$VENV_PATH/bin/python" ] || { echo "ERROR: no venv at $VENV_PATH; run scripts/setup_rorqual_env.sh first."; exit 1; }
if command -v module >/dev/null 2>&1; then module load httpproxy 2>/dev/null || true; fi

fetch() {  # fetch <url> <destination>
    if [ -s "$2" ]; then echo "have    $2"; return; fi
    echo "fetch   $1"
    curl -fL --retry 5 --retry-delay 10 -o "$2.part" "$1"
    mv "$2.part" "$2"
}

mkdir -p "$REPO_DIR/outs"
cd "$REPO_DIR"
for env in "${ENVS[@]}"; do
    case "$env" in
        tworoom) lewm_repo=lewm-tworooms ;;
        pusht)   lewm_repo=lewm-pusht ;;
        cube)    lewm_repo=lewm-cube ;;
        *) echo "ERROR: unknown environment '$env' (tworoom pusht cube)"; exit 1 ;;
    esac
    d="$STABLEWM_HOME/checkpoints/released_epiwm_$env"; mkdir -p "$d"
    fetch "$HF/basilboy/epiwm/resolve/main/$env/config.json" "$d/config.json"
    fetch "$HF/basilboy/epiwm/resolve/main/$env/weights.pt" "$d/weights.pt"

    d="$STABLEWM_HOME/checkpoints/released_lewm_$env"; mkdir -p "$d"
    fetch "$HF/quentinll/$lewm_repo/resolve/main/config.json" "$d/config.json"
    if [ ! -s "$d/weights.pt" ]; then
        fetch "$HF/quentinll/$lewm_repo/resolve/main/weights.pt" "$d/original_transformers4.bin"  # not *.pt: load_pretrained
        "$VENV_PATH/bin/python" "$REPO_DIR/worldmodel/convert_hf4_ckpt.py" "$d/original_transformers4.bin" "$d/weights.pt"
    else
        echo "have    $d/weights.pt"
    fi

    for run in "released_epiwm_$env" "released_lewm_$env"; do
        cmd=(sbatch --time=4:00:00 "--export=ALL,ENV_NAME=$env,RUN_NAME=$run,CKPT_FILE=weights.pt,EVAL_SETS=$EVAL_SETS"
             "$REPO_DIR/scripts/eval_epiwm_rorqual.sh")
        echo "+ ${cmd[*]}"
        if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
    done
done
