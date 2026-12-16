#!/bin/bash

#SBATCH --job-name=epiwm-cube-cache
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --cpus-per-task=8          # the work is waiting on the file system, not computing: few CPUs, many readers
#SBATCH --mem=32G
#SBATCH --time=2:00:00             # worst case; the log times every column (expected: minutes)
#SBATCH -o outs/%x-%j.out          # relative to the submit dir; `mkdir -p outs` first

# One-off: read what the Cube analyses need from cube_single_expert.h5 ONCE and keep it under
# $STABLEWM_HOME/cache/cube_single_expert/ (worldmodel/analysis/h5_cache.py):
#   - the state columns of cube_probe.py and cube_policy_check.py (~0.5 GB of .npy)
#   - the frames of cube_probe.py's default windows (500 windows, 200 lag windows, seed 0; ~0.5 GB)
# Why: every chunk of the 102 GB h5 is a separate read that waits on scratch, 0.05-2.5 s each depending on the
# cluster's load, and one small column is ~2000 of them (results/cube_probe_logs: 88 s to 5120 s per column).
# Here the reads are issued by WORKERS processes at once; afterwards every probe / policy-check job reads the cache
# sequentially, in seconds. A changed h5 (size or modification time) invalidates the cache; to force a rebuild,
#   rm -r $STABLEWM_HOME/cache/cube_single_expert
#
#   jid=$(sbatch --parsable scripts/cube_cache_rorqual.sh)
#   sbatch --dependency=afterok:$jid --export=ALL,RUN=cube_latent_s3072_w0.1 scripts/cube_probe_rorqual.sh
# Knobs: H5, CACHE_DIR, WORKERS (32: more readers than CPUs is fine, they are waiting on I/O), DRY_RUN=1.

# Don't use `-u`: virtualenv/activate scripts reference unbound vars.
set -eo pipefail

REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
source "$VENV_PATH/bin/activate"
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
export HDF5_USE_FILE_LOCKING=FALSE
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mpl_$$"
CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS"

cd "$REPO_DIR/worldmodel"
cmd=(python analysis/h5_cache.py --probe-defaults --workers "${WORKERS:-32}" ${H5:+--h5 "$H5"} ${CACHE_DIR:+--cache-dir "$CACHE_DIR"})
echo "+ ${cmd[*]}"
if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
