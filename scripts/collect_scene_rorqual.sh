#!/bin/bash

#SBATCH --job-name=epiwm-collect-scene
#SBATCH --account=rrg-bengioy-ad   # <-- EDIT: your DRAC allocation (rrg-.../def-...)
#SBATCH --array=0-9                # one task per shard: must be 0..SHARDS-1 (SHARDS defaults to 10)
#SBATCH --gpus-per-node=h100:1     # MuJoCo renders every frame off-screen; EGL needs the GPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00             # per shard; not measured on Rorqual, see "Budget"
#SBATCH -o outs/%x-%A_%a.out       # relative to the submit dir; `mkdir -p outs` in the repo root first

# Record the OGBench Scene dataset for worldmodel/train.py (data=scene) and eval.py (scene.yaml) on DRAC Rorqual,
# with worldmodel/collect.py: stable-worldmodel's Scene environment driven by its scripted expert, 224x224 frames.
# No public Scene file in this format is usable as is (in the ones recorded with the library's defaults the cube
# starts at the same spot in every episode and is rarely moved); collect.py's header lists what it does differently.
#
# Default: 10,000 episodes of 200 steps (2M frames, the size of LeWM's Cube data) in 10 shards of 1,000 episodes,
# one array task each, then one merge. Everything is written to $STABLEWM_HOME/datasets/ogbench/ on $SCRATCH:
# scene_play.shard<i>of10.h5 (about 12 GB each), merged into scene_play.h5 (about 120 GB; the merge needs room
# for both until the shards are deleted).
#
# From the repo root, after scripts/setup_rorqual_env.sh and `mkdir -p outs`:
#   # 1. check first (about 10 min): 20 episodes into scene_play_smoke.h5. The log ends with rows/s: 200,000 rows
#   #    per shard divided by it is the time a shard needs. Delete the file afterwards.
#   sbatch --array=0 --time=0:30:00 --export=ALL,SMOKE=1 scripts/collect_scene_rorqual.sh
#   # 2. the ten shards
#   sbatch scripts/collect_scene_rorqual.sh
#   # 3. the merge, once all ten are done (no GPU, no internet; <jobid> is what step 2 printed). It copies the
#   #    compressed frames as they are, so it is disk-bound: a few minutes.
#   sbatch --dependency=afterok:<jobid> --account=<your-account> --time=2:00:00 --cpus-per-task=2 --mem=8G \
#       -o outs/merge-scene-%j.out --wrap="bash $HOME/epijepa/scripts/collect_scene_rorqual.sh merge"
#   # then delete the shards (the merge prints the command) and train: scripts/train_epiwm_scene_rorqual.sh
# A shard that finished is skipped when the array is resubmitted; one that was cut off is recorded again from
# the start. A different size: --array=0-<n-1> --export=ALL,SHARDS=<n>,EPISODES=<total>, and SHARDS=<n> for the merge.
#
# Budget: unknown until the smoke run. Rendering dominates: 0.17 s per frame with software rendering on two CPU
# cores, a few ms on a GPU. If a shard would not fit in the time limit, raise --time or use more, smaller shards.
# If the node has no usable EGL the script falls back to OSMesa (software), which is roughly 50x slower: then
# cancel and ask for a different node type instead of waiting.

set -eo pipefail

REPO_DIR="${REPO_DIR:-$HOME/epijepa}"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
source "$VENV_PATH/bin/activate"
export STABLEWM_HOME="${STABLEWM_HOME:-$SCRATCH/stablewm}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export HDF5_USE_FILE_LOCKING=FALSE   # Lustre does not support the locks HDF5 takes by default
cd "$REPO_DIR/worldmodel"

EPISODES="${EPISODES:-10000}"
SHARDS="${SHARDS:-10}"
NUM_ENVS="${NUM_ENVS:-10}"
SEED="${SEED:-0}"

run() {  # echo the command; skip it under DRY_RUN=1
    echo "+ $*"
    if [ "${DRY_RUN:-0}" != 1 ]; then "$@"; fi
}

if [ "${1:-}" = merge ]; then
    run python collect.py merge scene --shards "$SHARDS"
    exit 0
fi

# --- pick a GL backend that renders here (as scripts/eval_epiwm_rorqual.sh does) -------------------------------
if [ "${DRY_RUN:-0}" != 1 ]; then
    GL_OK=""
    for gl in ${MUJOCO_GL_CANDIDATES:-egl osmesa}; do
        if MUJOCO_GL="$gl" python - <<'PYEOF'
import os
import numpy as np
import stable_worldmodel as swm

w = swm.World("swm/OGBScene-v0", num_envs=1, image_shape=(224, 224), max_episode_steps=10, multiview=False,
              width=224, height=224, visualize_info=False, terminate_at_goal=False, mode="data_collection")
w.reset()
px = np.asarray(w.infos["pixels"])
assert px.size and px.std() > 0, f"rendered frame is blank: shape {px.shape}"
print(f"environment OK: swm/OGBScene-v0 renders with MUJOCO_GL={os.environ.get('MUJOCO_GL')}, pixels {px.shape}", flush=True)
os._exit(0)  # skip the renderer's teardown, which can raise at interpreter exit
PYEOF
        then GL_OK="$gl"; break; fi
        echo "$(date) environment check failed with MUJOCO_GL=$gl (traceback above)."
    done
    [ -n "$GL_OK" ] || { echo "ERROR: Scene does not build or render on $(hostname)."; exit 2; }
    export MUJOCO_GL="$GL_OK"
    if [ "$GL_OK" != egl ]; then echo "$(date) WARNING: software rendering (MUJOCO_GL=$GL_OK): expect about 50x slower collection."; fi
fi

if [ "${SMOKE:-0}" = 1 ]; then
    run python collect.py scene --episodes "${SMOKE_EPISODES:-20}" --num-envs "$NUM_ENVS" --seed "$SEED" --overwrite \
        --out "$STABLEWM_HOME/datasets/ogbench/scene_play_smoke.h5"
    exit 0
fi

IDX=${SLURM_ARRAY_TASK_ID:-0}
if [ "$IDX" -ge "$SHARDS" ]; then
    echo "Array index $IDX >= SHARDS=$SHARDS; nothing to do."
    exit 0
fi
echo "$(date) shard $IDX of $SHARDS, $EPISODES episodes in total"
run python collect.py scene --episodes "$EPISODES" --shard "$IDX/$SHARDS" --num-envs "$NUM_ENVS" --seed "$SEED"
echo "$(date) shard $IDX finished."
