#!/bin/bash

# First look at the two fixes for the static-background failure, each on its own and without baselines. (The
# baselines are scripts/launch_comparison.sh; rerun that once one of these is worth comparing.) Login node, repo root:
#   bash scripts/launch_background_fixes.sh                       # TwoRoom + wood, seed 3072: 8 + 4 runs
#   FIX=skip  bash scripts/launch_background_fixes.sh             # only the skip-frame target
#   FIX=stale bash scripts/launch_background_fixes.sh             # only the stale-noise augmentation
#   CONDITIONS="wood clean s12" bash scripts/launch_background_fixes.sh   # also clean frames and per-frame noise
#   ENV_NAME=cube bash scripts/launch_background_fixes.sh         # Cube (wood = woodcube there)
#   SEEDS="3072 2 3" bash scripts/launch_background_fixes.sh      # three seeds
#   DRY_RUN=1 bash scripts/launch_background_fixes.sh             # print the sbatch commands only
# Follow with scripts/sweep_status.sh; the table is  python3 scripts/results_table.py --n 200
#
# The failure: with a wood background that is fixed within an episode (worldmodel/distractor.py, EpisodeWood), the
# latent score pays for the background, because nothing is more predictable from (z_t, a_t) than content that
# never changes. Two ways out, both in worldmodel/train.py:
#
#   skip   ARMS=latent_skip. The readout from (z_t, a_t) is scored on z_{t+1} - z_{t-1} instead of z_{t+1}.
#          What is identical in the two outer frames cancels, so static content earns exactly nothing, and because
#          the subtracted frame is not the input, per-frame noise earns ~nothing either (held-out scoring).
#          The score is in different units from the plain latent score (about a third of the bits for the same
#          state in a synthetic check, and S0 is measured on the new target), so lambda is swept:
#          WEIGHTS (default "0.1 0.3 1 3") x in-sample / held-out.
#          It uses 2 rows per 4-frame window instead of 3 (256 rows per batch).
#   stale  STALE=<p> on the plain latent arm at the lambda it does best with on clean frames (LATENT_W). A
#          training augmentation: on each frame, with probability p, everything that did not change within the
#          window is filled with per-frame noise, so static content becomes unpredictable; evaluation is on the
#          usual wood frames. STALE_PS (default "0.5 0.75") x in-sample / held-out.
#          It hides resting objects as well as the background (Cube: the cube is at rest in 39% of the windows).
#
# What would count as working: wood success well above the plain latent score's (about 30% on TwoRoom, where
# MotionJEPA reports 28.8 for LeWM and 100 for an inverse-dynamics regulariser), without losing the clean and
# per-frame-noise results (98.3 and 99.7 for latent at lambda 0.1), which is what CONDITIONS="wood clean s12" checks.
# Neither has been trained yet: the evidence so far is the score on synthetic latents (worldmodel/smoke_test.py).

set -eo pipefail

ENV_NAME="${ENV_NAME:-tworoom}"
FIX="${FIX:-skip stale}"
CONDITIONS="${CONDITIONS:-wood}"
SEEDS="${SEEDS:-3072}"
SKIP_WEIGHTS="${WEIGHTS:-0.1 0.3 1 3}"
STALE_PS="${STALE_PS:-0.5 0.75}"
HELDOUTS="${HELDOUTS:-0 1}"          # 0 = in-sample score, 1 = held-out (cross-fitted)
NSEEDS=$(echo $SEEDS | wc -w)
NWEIGHTS=$(echo $SKIP_WEIGHTS | wc -w)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$ENV_NAME" in
    tworoom) SCRIPT="$DIR/train_epiwm_rorqual.sh";       LATENT_W="${LATENT_W:-0.1}";  WOOD=wood ;;
    cube)    SCRIPT="$DIR/train_epiwm_cube_rorqual.sh";  LATENT_W="${LATENT_W:-0.03}"; WOOD=woodcube ;;
    pusht)   SCRIPT="$DIR/train_epiwm_pusht_rorqual.sh"; LATENT_W="${LATENT_W:-0.1}";  WOOD=wood ;;
    *) echo "ERROR: unknown ENV_NAME '$ENV_NAME' (tworoom cube pusht)"; exit 1 ;;
esac
mkdir -p outs

submit() {  # submit <array size> <exports>
    local cmd=(sbatch "--array=0-$(( $1 - 1 ))" "--export=ALL,SEEDS=$SEEDS,$2" "$SCRIPT")
    echo "+ ${cmd[*]}"
    if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
}

for COND in $CONDITIONS; do
    case "$COND" in
        clean) D="" ;;
        wood)  D="DISTRACTOR=$WOOD," ;;
        s12|28) D="DISTRACTOR=$COND," ;;
        *) echo "ERROR: unknown condition '$COND' (wood clean s12 28)"; exit 1 ;;
    esac
    for HO in $HELDOUTS; do
        for F in $FIX; do
            case "$F" in
                skip)  submit $(( NWEIGHTS * NSEEDS )) "${D}HELDOUT=$HO,ARMS=latent_skip,WEIGHTS=$SKIP_WEIGHTS" ;;
                stale) for P in $STALE_PS; do
                           submit "$NSEEDS" "${D}HELDOUT=$HO,ARMS=latent,WEIGHTS=$LATENT_W,STALE=$P"
                       done ;;
                *) echo "ERROR: unknown FIX '$F' (skip stale)"; exit 1 ;;
            esac
        done
    done
done
