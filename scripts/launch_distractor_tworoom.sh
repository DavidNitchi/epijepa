#!/bin/bash

# Noise-distractor experiment on TwoRoom: submit every arm, each trained AND evaluated with unpredictable noise
# drawn on every frame (worldmodel/distractor.py; scripts/train_epiwm_rorqual.sh with DISTRACTOR set).
# Two layouts, i.e. two conditions of the experiment (DISTRACTOR picks one per launch):
#   DISTRACTOR=28   corner: a 28-px patch of random colours, always top-right. Trivially ignorable, so it isolates
#                   whether the objective rewards encoding noise.
#   DISTRACTOR=s12  scatter: 12 of the 256 14-px cells (4.7% of the image) at random positions, random grey level,
#                   never on or next to the agent. A noisy observation that cannot be ignored by position.
#                   s26 is 10% of the image.
# Run on a login node from the repo root:
#   bash scripts/launch_distractor_tworoom.sh                 # corner; 4 arms x 3 seeds = 12 tasks of about 1.5 h each
#   DISTRACTOR=s12 bash scripts/launch_distractor_tworoom.sh  # scatter, same 12 tasks
#   SEEDS="3072" bash scripts/launch_distractor_tworoom.sh    # one seed only
#   DRY_RUN=1 bash scripts/launch_distractor_tworoom.sh       # print the sbatch commands, submit nothing
#   # end-to-end check of the new code path first (200 steps, 50-start evaluation, one task):
#   sbatch --array=0 --time=0:30:00 --export=ALL,DISTRACTOR=s12,STEPS=200,RUN_TAG=smoke,EVAL_SETS=50 scripts/train_epiwm_rorqual.sh
#
# The noise is unpredictable (redrawn independently per frame) but visible. What each regulariser is expected
# to do with it, which is what the experiment tests:
#   sigreg           pushes every embedding dimension towards a Gaussian; the patch is a free source of variance
#   frame            rewards whatever is readable from the frame's pixels, which the patch is
#   latent           rewards z_{t+1} being predictable from (z_t, a_t); in-sample scoring still pays most of the
#                    score for unpredictable content
#   latent, held-out pays nothing for unpredictable content
# Clean-frame results for the same settings (success on 50 / 200 starts): sigreg 89 / 85.5 (repo, 2 seeds),
# frame 100 / 100, latent 99.3 / 98.3 (3 seeds), latent held-out 100 / 99.7 (3 seeds).
# Each arm uses the lambda it was run with on clean TwoRoom: frame 0.03 (published), latent 0.1.
# Runs are tagged _noise<spec> (_noise28, _noises12); follow them with scripts/sweep_status.sh, results land in outs/tworoom_success.tsv.

set -eo pipefail

DISTRACTOR="${DISTRACTOR:-28}"
SEEDS="${SEEDS:-3072 2 3}"
NSEEDS=$(echo $SEEDS | wc -w)
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/train_epiwm_rorqual.sh"
mkdir -p outs

submit() {  # submit <number of arms> <extra exports>
    local last=$(( $1 * NSEEDS - 1 ))
    local cmd=(sbatch "--array=0-$last" "--export=ALL,DISTRACTOR=$DISTRACTOR,SEEDS=$SEEDS,$2" "$SCRIPT")
    echo "+ ${cmd[*]}"
    if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
}

submit 2 'ARMS=sigreg frame,WEIGHTS=0.03'      # sigreg ignores the weight (LeWM's 0.09); frame at its published 0.03
submit 1 'ARMS=latent,WEIGHTS=0.1'             # latent, in-sample scoring
submit 1 'ARMS=latent,WEIGHTS=0.1,HELDOUT=1'   # latent, held-out scoring
