"""Look at a distractor on real dataset frames, drawn exactly as train.py draws it (CPU, seconds; h5py + PIL).

  python worldmodel/analysis/show_distractor.py --env cube --spec rect2 --out cube_rect2.png
  python worldmodel/analysis/show_distractor.py --env tworoom --spec rect2 --out tw_rect2.png
  python worldmodel/analysis/show_distractor.py --env cube --spec woodcube --out cube_wood.png

The figure has two parts. Top: random frames of the dataset, each shown clean and with the distractor, in pairs.
Bottom: one episode, every `--stride` frames (the frames one training window holds, at the default 5), so a
rectangle's motion between the frames the model sees is visible. The episodes and steps are the dataset's own
columns and the seed is the training seed (`--seed`, default 3072, the scripts' default), so the rectangles or
the wood crop are the ones that run trained on. In training the rectangles are drawn on the GPU (gpu_aug.py); the
GPU drawing equals this CPU one (test_gpu_aug.py).

Why this script: the evaluation videos written by stable_worldmodel (env_<i>.mp4) show the simulator's frames,
which the distractor never touches. What the planner was shown is in planner_view_env_<i>.mp4 (eval.py).
Needs $STABLEWM_HOME (datasets/ and, for wood and Cube's rectangles, assets/wood).
"""
import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401  (registers the compression filters of the dataset's pixels)
except ImportError:
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from distractor import EdgeRects, EpisodeWood, is_rect, is_wood, rect_env  # noqa: E402

H5 = {"tworoom": "tworoom.h5", "cube": "ogbench/cube_single_expert.h5", "pusht": "pusht_expert_train.h5",
      "reacher": "reacher.h5", "scene": "ogbench/scene_play.h5"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env", default="tworoom", choices=sorted(H5))
    ap.add_argument("--spec", default="rect2", help="rect<N>[s<k>], wood, wood<name> (woodcube, woodreacher)")
    ap.add_argument("--h5", default=None, help="dataset file (default $STABLEWM_HOME/datasets/<the env's file>)")
    ap.add_argument("--seed", type=int, default=3072, help="the run's training seed (seeds the distractor)")
    ap.add_argument("--n", type=int, default=6, help="random frames, each shown clean and with the distractor")
    ap.add_argument("--stride", type=int, default=5, help="frames apart in the episode strip (the model's frameskip)")
    ap.add_argument("--strip", type=int, default=8, help="frames in the episode strip")
    ap.add_argument("--pick", type=int, default=0, help="seed for which frames and which episode are shown")
    ap.add_argument("--out", default="distractor.png")
    a = ap.parse_args()
    h5 = a.h5 or os.path.join(os.environ["STABLEWM_HOME"], "datasets", H5[a.env])
    assert is_rect(a.spec) or is_wood(a.spec), "per-frame noise (28, s12) is drawn on the normalised image: not shown here"
    if is_rect(a.spec):
        rects = EdgeRects(a.spec, seed=a.seed, env=rect_env(h5))
        draw = lambda x, ep, st: rects(x, ep, st)
    else:
        wood = EpisodeWood(a.spec, seed=a.seed)
        draw = lambda x, ep, st: wood(x, ep)

    g = np.random.default_rng(a.pick)
    with h5py.File(h5, "r") as f:
        ep_key = next(c for c in ("ep_idx", "episode_idx") if c in f)
        ep_all, step_all = f[ep_key][:].reshape(-1), f["step_idx"][:].reshape(-1)
        rows = np.sort(g.choice(len(ep_all), a.n, replace=False))
        pix = np.stack([f["pixels"][int(r)] for r in rows])
        # the strip: an episode long enough for it, from a random start
        span = (a.strip - 1) * a.stride
        starts = np.nonzero(np.r_[ep_all[span:] == ep_all[:-span] if span else np.ones(len(ep_all), bool)])[0]
        s0 = int(g.choice(starts))
        srows = s0 + a.stride * np.arange(a.strip)
        spix = np.stack([f["pixels"][int(r)] for r in srows])
    if pix.shape[-1] != 3:  # channels first in the file
        pix, spix = np.moveaxis(pix, 1, -1), np.moveaxis(spix, 1, -1)
    pix, spix = np.ascontiguousarray(pix), np.ascontiguousarray(spix)

    top = np.concatenate([np.concatenate([p, d], 0) for p, d in zip(pix, draw(pix, ep_all[rows], step_all[rows]))], 1)
    bottom = np.concatenate(list(draw(spix, ep_all[srows], step_all[srows])), 1)
    h, w = top.shape[0], max(top.shape[1], bottom.shape[1])
    canvas = np.full((h + 8 + bottom.shape[0], w, 3), 255, np.uint8)
    canvas[:h, :top.shape[1]] = top
    canvas[h + 8:, :bottom.shape[1]] = bottom
    changed = (draw(pix, ep_all[rows], step_all[rows]) != pix).any(-1).mean()
    from PIL import Image
    Image.fromarray(canvas).save(a.out)
    print(f"{a.out}: {a.env} {a.spec} seed {a.seed}; top: {a.n} random frames (clean above, distracted below), "
          f"{100 * changed:.1f}% of their pixels changed; bottom: episode {int(ep_all[s0])}, steps "
          f"{int(step_all[s0])}..{int(step_all[srows[-1]])} every {a.stride}")


if __name__ == "__main__":
    main()
