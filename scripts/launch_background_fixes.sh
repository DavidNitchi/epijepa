#!/bin/bash

# The candidate fixes for distractors that the latent score pays for, each on its own and without baselines. (The
# baselines are scripts/launch_comparison.sh with the same BACKGROUND.) Login node, repo root:
#   bash scripts/launch_background_fixes.sh                       # TwoRoom, action-centred score: 4 lambdas x
#                                                                 # (CF-JEPA's rectangles, wood, clean) = 12 runs
#   CONDITIONS=rect2 bash scripts/launch_background_fixes.sh      # only the rectangles (4 runs)
#   FIX="act skip" bash scripts/launch_background_fixes.sh        # also the skip-frame target
#   FIX=stale CONDITIONS=wood bash scripts/launch_background_fixes.sh     # the stale-noise augmentation
#   CONDITIONS="rect2 wood clean s12" bash scripts/launch_background_fixes.sh   # also per-frame noise
#   ENV_NAME=cube CONDITIONS="wood clean" bash scripts/launch_background_fixes.sh   # Cube (wood = woodcube there)
#   SEEDS="3072 2 3" bash scripts/launch_background_fixes.sh      # three seeds
#   STEPS=54000 RUN_TAG=e10 bash scripts/launch_background_fixes.sh   # CF-JEPA's training length (10 epochs); the tag
#                                                                 # keeps these apart from the 30,000-step runs, and
#                                                                 # the table then needs --keep-tagged --any-ckpt
#   DRY_RUN=1 bash scripts/launch_background_fixes.sh             # print the sbatch commands only
# Follow with scripts/sweep_status.sh; the table is  python3 scripts/results_table.py --n 200
#
# The failure: the latent score pays for anything in z_{t+1} that is predictable from (z_t, a_t), whether or not
# the agent has any say in it. A wood background fixed within an episode (CONDITIONS=wood, EpisodeWood) earns
# more than the state, and so does a distractor that moves predictably. Three ways out, all in worldmodel/train.py:
#
#   act    ARMS=latent_act, held-out only. The change z_{t+1} - z_t is scored against features of (z_t, a_t) with
#          their average over the batch's other actions removed, so only what THIS action changes can be
#          explained: the learnable structure in the consequences of actions. Static content, per-frame noise and
#          content that moves on its own all earn ~0 in a synthetic check (worldmodel/smoke_test.py), in any
#          mixture of the latent dimensions. In-sample it pays for whatever varies, hence held-out.
#          lambda is swept (WEIGHTS, default "0.1 0.3 1 3"): the score is in different units from the plain
#          latent score (about 20 bits against 50 for the same state) and S0 is measured on the new target.
#   skip   ARMS=latent_skip. The readout from (z_t, a_t) is scored on z_{t+1} - z_{t-1}: static content cancels
#          and per-frame noise earns ~0 (held-out), but a distractor that moves predictably is paid more than
#          the state. Same lambda sweep, in-sample and held-out. Best wood result so far: 60% on TwoRoom.
#   stale  STALE=<p> on the plain latent arm at LATENT_W: a training augmentation that fills whatever did not
#          change within the window with per-frame noise. STALE_PS (default "0.5 0.75") x in-sample / held-out.
#          It did not help on TwoRoom with wood (about 30%, as without it).
#
# Conditions: rect2 = CF-JEPA's two sliding rectangles (TwoRoom only; rect<N>, or rect2s5 for the speed per model
# step), wood = static per-episode background, clean, s12 / 28 = per-frame noise. Reference numbers on TwoRoom:
#   rectangles, N = 2 (CF-JEPA Table III):  LeWM 0.33   SMWM (inverse dynamics) 0.98   CF-JEPA 0.95
#   wood (MotionJEPA):                      LeWM 28.8   inverse-dynamics regulariser 100
#   here, plain latent score: wood about 30; clean 98.3 and per-frame noise 99.7 at lambda 0.1
# Nothing in this file has a trained result for latent_act yet: the evidence is the score on synthetic latents.

set -eo pipefail

ENV_NAME="${ENV_NAME:-tworoom}"
FIX="${FIX:-act}"
CONDITIONS="${CONDITIONS:-rect2 wood clean}"
SEEDS="${SEEDS:-3072}"
SWEEP="${WEIGHTS:-0.1 0.3 1 3}"
STALE_PS="${STALE_PS:-0.5 0.75}"
HELDOUTS="${HELDOUTS:-0 1}"          # skip and stale: 0 = in-sample score, 1 = held-out. act is always held-out
NSEEDS=$(echo $SEEDS | wc -w)
NWEIGHTS=$(echo $SWEEP | wc -w)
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
        rect*) [ "$ENV_NAME" = tworoom ] || { echo "ERROR: the sliding rectangles are only set up for tworoom"; exit 1; }
               D="DISTRACTOR=$COND," ;;
        s12|28) D="DISTRACTOR=$COND," ;;
        *) echo "ERROR: unknown condition '$COND' (rect2 wood clean s12 28)"; exit 1 ;;
    esac
    for F in $FIX; do
        case "$F" in
            act)   submit $(( NWEIGHTS * NSEEDS )) "${D}HELDOUT=1,ARMS=latent_act,WEIGHTS=$SWEEP" ;;
            skip)  for HO in $HELDOUTS; do
                       submit $(( NWEIGHTS * NSEEDS )) "${D}HELDOUT=$HO,ARMS=latent_skip,WEIGHTS=$SWEEP"
                   done ;;
            stale) for HO in $HELDOUTS; do for P in $STALE_PS; do
                       submit "$NSEEDS" "${D}HELDOUT=$HO,ARMS=latent,WEIGHTS=$LATENT_W,STALE=$P"
                   done; done ;;
            *) echo "ERROR: unknown FIX '$F' (act skip stale)"; exit 1 ;;
        esac
    done
done
