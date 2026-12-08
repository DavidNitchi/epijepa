#!/bin/bash

#SBATCH --job-name=bench-loader
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --gpus-per-node=h100:1     # only for the host->GPU copy timing; no model is trained
#SBATCH --cpus-per-task=8          # as the TwoRoom training jobs; raise it to test more workers (see WORKERS_LIST)
#SBATCH --mem=48G
#SBATCH --time=0:45:00
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` in the repo root first

# Data-pipeline benchmark (worldmodel/bench_loader.py): the dataset, transform chain and DataLoader of train.py
# with no model, from the node-local copy of the dataset, as in training. For each (distractor, num_workers) it
# prints the per-sample CPU cost of the raw read and of every transform, and the loader's batches/s: the ceiling
# on training it/s. The first configuration also prints the stable_worldmodel dataset class and its source.
#
# Submit from the repo root:
#   sbatch scripts/bench_loader_rorqual.sh                                         # TwoRoom: clean, rect2, 28 at 6 workers
#   sbatch --cpus-per-task=16 --export=ALL,WORKERS_LIST="6 12 14" scripts/bench_loader_rorqual.sh
#   sbatch --export=ALL,DISTRACTORS="0 rect2",WORKERS_LIST="6" scripts/bench_loader_rorqual.sh
#   sbatch --export=ALL,ENV_NAME=cube --mem=64G --time=1:30:00 scripts/bench_loader_rorqual.sh   # staging Cube takes long
# Read the result with: grep SUMMARY outs/bench-loader-<jobid>.out

ENV_NAME="${ENV_NAME:-tworoom}"
case "$ENV_NAME" in
    tworoom) DATA_CFG=tworoom; H5_REL="tworoom.h5" ;;
    cube)    DATA_CFG=ogb;     H5_REL="ogbench/cube_single_expert.h5" ;;
    pusht)   DATA_CFG=pusht;   H5_REL="pusht_expert_train.h5" ;;
    scene)   DATA_CFG=scene;   H5_REL="ogbench/scene_play.h5" ;;
    reacher) DATA_CFG=dmc;     H5_REL="reacher.h5" ;;
    *) echo "ERROR: unknown ENV_NAME '$ENV_NAME' (tworoom cube pusht scene reacher)"; exit 1 ;;
esac
DISTRACTORS=(${DISTRACTORS:-0 rect2 28})   # rect* only for tworoom and reacher
WORKERS_LIST=(${WORKERS_LIST:-6})
BATCHES="${BATCHES:-100}"

set -eo pipefail
REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
source "${VENV_PATH:-$REPO_DIR/.venv}/bin/activate"
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export HDF5_USE_FILE_LOCKING=FALSE

# --- stage the dataset to node-local disk, as train_epiwm_rorqual.sh does ---------
SRC_H5="$STABLEWM_HOME/datasets/$H5_REL"
[ -s "$SRC_H5" ] || { echo "ERROR: $SRC_H5 not found"; exit 1; }
H5="$SRC_H5"
if [ -n "${SLURM_TMPDIR:-}" ]; then
    need_kb=$(du -k "$SRC_H5" | cut -f1 || true)
    avail_kb=$(df -Pk "$SLURM_TMPDIR" 2>/dev/null | awk 'NR==2 {print $4}' || true)
    if [[ "$need_kb" =~ ^[0-9]+$ ]] && [[ "$avail_kb" =~ ^[0-9]+$ ]] && [ "$avail_kb" -gt "$(( need_kb + need_kb / 10 ))" ]; then
        t0=$SECONDS
        mkdir -p "$(dirname "$SLURM_TMPDIR/stablewm/datasets/$H5_REL")"
        if cp "$SRC_H5" "$SLURM_TMPDIR/stablewm/datasets/$H5_REL"; then
            H5="$SLURM_TMPDIR/stablewm/datasets/$H5_REL"
            echo "$(date) staged dataset to $H5 in $(( SECONDS - t0 ))s"
        fi
    fi
fi
[ "$H5" = "$SRC_H5" ] && echo "$(date) NOT staged: reading $SRC_H5 from Lustre (numbers will not match training conditions)"

echo "$(date) node=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} (nproc $(nproc)) env=$ENV_NAME distractors=${DISTRACTORS[*]} workers=${WORKERS_LIST[*]}"
cd "$REPO_DIR/worldmodel"
SUMMARY="$(mktemp)"
first=1
for d in "${DISTRACTORS[@]}"; do
    for w in "${WORKERS_LIST[@]}"; do
        echo; echo "############ distractor=$d num_workers=$w ############"
        python bench_loader.py "data=$DATA_CFG" "data.dataset.name=$H5" "distractor=$d" "num_workers=$w" \
            "bench_batches=$BATCHES" "bench_source=$first" "$@" 2>&1 | tee -a "$SUMMARY" \
            || echo "FAILED: distractor=$d num_workers=$w" | tee -a "$SUMMARY"
        first=0
    done
done
echo; echo "===== summary ====="
grep -h -E "SUMMARY|FAILED" "$SUMMARY" || true
echo "$(date) done"
