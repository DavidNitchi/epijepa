#!/bin/bash

# Submit every arm for one environment and one background condition, each trained AND evaluated under that
# condition, all through this repo's own pipeline so the cells of one table are comparable. Login node, repo root:
#   bash scripts/launch_comparison.sh                                  # TwoRoom, clean frames: 4 arms x 3 seeds
#   BACKGROUND=wood bash scripts/launch_comparison.sh                  # TwoRoom, static wood background
#   BACKGROUND=rect2 bash scripts/launch_comparison.sh                 # TwoRoom, CF-JEPA's two sliding rectangles
#   ENV_NAME=reacher bash scripts/launch_comparison.sh                 # Reacher, clean
#   ENV_NAME=reacher BACKGROUND=rect2 bash scripts/launch_comparison.sh   # Reacher with the rectangles
#   ENV_NAME=cube bash scripts/launch_comparison.sh                    # Cube, clean (our own SIGReg and frame controls)
#   ENV_NAME=cube BACKGROUND=wood bash scripts/launch_comparison.sh    # Cube, static wood background
#   ENV_NAME=cube BACKGROUND=rect2 bash scripts/launch_comparison.sh   # Cube with the rectangles (under the arm and cube)
#   ENV_NAME=scene bash scripts/launch_comparison.sh                   # OGBench Scene (clean only)
#   SEEDS="3072" ENV_NAME=cube BACKGROUND=wood bash scripts/launch_comparison.sh   # one seed
#   DRY_RUN=1 ENV_NAME=cube BACKGROUND=wood bash scripts/launch_comparison.sh      # print the sbatch commands only
# then, for Cube and Scene, the floor (once per environment; the background does not matter to a random policy):
#   sbatch --time=1:00:00 --export=ALL,ENV_NAME=cube,RUN_NAME=random scripts/eval_epiwm_rorqual.sh
# and the table:  python3 scripts/results_table.py --n 200
#
# Arms: sigreg (LeWM), frame (EpiWM as published), latent (the latent-dynamics score, in-sample) and latent
# held-out (cross-fitted). lambda per environment is the value each score did best with on clean frames where
# that is known (override with FRAME_W / LATENT_W):
#   tworoom  frame 0.03 (published)   latent 0.1  (sweep on 200 starts: 77.5 / 99 / 80 at 0.03 / 0.1 / 0.3)
#   cube     frame 0.03 (published)   latent 0.03 (82 / 68 / 64 at 0.03 / 0.1 / 0.3, one seed)
#   pusht    frame 0.1  (published)   latent 0.1  (not tuned)
#   scene    frame 0.03, latent 0.03  (Cube's values; nothing is tuned on Scene)
# The held-out arm reuses the in-sample lambda, which was not tuned for it anywhere but TwoRoom.
#
# BACKGROUND=wood is the static-background distractor (worldmodel/distractor.py, EpisodeWood; MotionJEPA's
# protocol): one wood crop per episode wherever the frame shows background, identical in every frame of the
# episode. It is the opposite of the per-frame noise of scripts/launch_distractor_tworoom.sh: perfectly
# predictable in time, different in every episode, irrelevant to the task. What to expect, which is what the
# experiment tests:
#   sigreg            the background is a free, cross-episode source of variance to fill its Gaussian with
#   frame             rewards whatever is readable from the pixels, which the background is
#   latent            rewards z_{t+1} being predictable from (z_t, a_t): a static background is, so it earns
#                     credit (in a synthetic check, nearly as much as controllable state). This is the case the
#                     latent score should NOT be expected to win by construction; the question is how much it loses
#   latent, held-out  the same: cross-fitting removes credit for unpredictable content, not for static content
# Reference points from MotionJEPA's released table, same distractor, same 25-step goal and CEM settings (their
# training recipe differs: 10 epochs, batch 64), Cube / Push-T / TwoRoom:
#   LeWM (SIGReg) 43.6 / 4.0 / 28.8        inverse-dynamics regulariser 76.0 / 83.6 / 100.0
# against 74 / 96 / 87 on clean frames in the LeWM paper.
# Needs scripts/download_wood_assets_rorqual.sh once. Runs are tagged _noisewood (TwoRoom, Push-T),
# _noisewoodcube (Cube) or _noisewoodreacher (Reacher); the clean runs carry no tag and are skipped if they already exist.
#
# BACKGROUND=rect2 (TwoRoom, Reacher, Cube, Push-T) is CF-JEPA's moving-distractor protocol (Byrd, Wright & Ha, arXiv:2610.00727;
# worldmodel/distractor.py, EdgeRects): two coloured rectangles per episode, 49 px deep from a random frame edge
# and 18-36 px wide, sliding along the edge at a constant 3-18 px per step, in training and in evaluation, the
# goal image included (rect<N> for N of them; rect2s5 if "step" is read as a model step). Their Table III, N = 2,
# TwoRoom / Cube / Push-T / Reacher, same 25-step goal and CEM settings (300 samples, 30 iterations):
#   LeWM (SIGReg) 0.33 / 0.42 / 0.01 / 0.07     SMWM (inverse dynamics) 0.98 / 0.84 / 0.86 / 0.10
#   CF-JEPA       0.95 / 0.85 / 0.87 / 0.48     without distractors: 0.87 / 0.99 / 0.95 on TwoRoom,
#                                               0.86 / 0.66 / 0.61 on Reacher (LeWM / SMWM / CF-JEPA)
# The sigreg arm here is the like-for-like check on their LeWM number. Differences that remain: they train for
# 10 epochs (about 54,000 steps at batch 128 on TwoRoom; STEPS=54000 RUN_TAG=e10 matches it and keeps those runs
# apart, with --keep-tagged --any-ckpt for the table; the default here is 30,000 steps),
# they released no code, and their text does not say whether the goal image carries the rectangles, whether a
# rectangle wraps around, or what colours are drawn (see the notes above EdgeRects for what was assumed).
# The action-centred score (ARMS=latent_act) is not among the four arms below: scripts/launch_background_fixes.sh.

set -eo pipefail

ENV_NAME="${ENV_NAME:-tworoom}"
BACKGROUND="${BACKGROUND:-clean}"
SEEDS="${SEEDS:-3072 2 3}"
NSEEDS=$(echo $SEEDS | wc -w)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$ENV_NAME" in
    tworoom) SCRIPT="$DIR/train_epiwm_rorqual.sh";       FRAME_W="${FRAME_W:-0.03}"; LATENT_W="${LATENT_W:-0.1}";  WOOD=wood ;;
    cube)    SCRIPT="$DIR/train_epiwm_cube_rorqual.sh";  FRAME_W="${FRAME_W:-0.03}"; LATENT_W="${LATENT_W:-0.03}"; WOOD=woodcube ;;
    pusht)   SCRIPT="$DIR/train_epiwm_pusht_rorqual.sh"; FRAME_W="${FRAME_W:-0.1}";  LATENT_W="${LATENT_W:-0.1}";  WOOD=wood ;;
    scene)   SCRIPT="$DIR/train_epiwm_scene_rorqual.sh"; FRAME_W="${FRAME_W:-0.03}"; LATENT_W="${LATENT_W:-0.03}"; WOOD="" ;;
    reacher) SCRIPT="$DIR/train_epiwm_reacher_rorqual.sh"; FRAME_W="${FRAME_W:-0.03}"; LATENT_W="${LATENT_W:-0.1}"; WOOD=woodreacher ;;
    *) echo "ERROR: unknown ENV_NAME '$ENV_NAME' (tworoom cube pusht scene reacher)"; exit 1 ;;
esac
case "$BACKGROUND" in
    clean) D_EXPORT="" ;;
    wood)  [ -n "$WOOD" ] || { echo "ERROR: no static-background mask is defined for $ENV_NAME (see worldmodel/distractor.py)"; exit 1; }
           D_EXPORT="DISTRACTOR=$WOOD," ;;
    rect*) [ "$ENV_NAME" != scene ] || { echo "ERROR: the sliding rectangles are set up for tworoom, reacher, cube and pusht, not scene (see worldmodel/distractor.py, RECT_ENVS)"; exit 1; }
           D_EXPORT="DISTRACTOR=$BACKGROUND," ;;
    *) echo "ERROR: unknown BACKGROUND '$BACKGROUND' (clean wood rect2)"; exit 1 ;;
esac
mkdir -p outs

submit() {  # submit <number of arms> <extra exports>
    local last=$(( $1 * NSEEDS - 1 ))
    local cmd=(sbatch "--array=0-$last" "--export=ALL,${D_EXPORT}SEEDS=$SEEDS,$2" "$SCRIPT")
    echo "+ ${cmd[*]}"
    if [ "${DRY_RUN:-0}" != 1 ]; then "${cmd[@]}"; fi
}

submit 1 "ARMS=sigreg"                               # LeWM's regulariser (weight 0.09; WEIGHTS does not apply)
submit 1 "ARMS=frame,WEIGHTS=$FRAME_W"               # frame score
submit 1 "ARMS=latent,WEIGHTS=$LATENT_W"             # latent-dynamics score, in-sample
submit 1 "ARMS=latent,WEIGHTS=$LATENT_W,HELDOUT=1"   # latent-dynamics score, held-out
