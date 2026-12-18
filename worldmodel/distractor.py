"""Distractors. NoisePatch: part of every frame replaced by unpredictable content (a "noisy TV"), described below.
EpisodeWood (second half of this file): the background replaced by content that is fixed within an episode.
StaleNoise is not a distractor but a training augmentation against the second kind.
EdgeRects (end of this file): coloured rectangles sliding along the frame edges, CF-JEPA's moving distractors.

The content is redrawn independently for every frame. It is visible in the image (so anything that rewards
keeping what is readable from the pixels is rewarded for encoding it) but carries no information about the past
or the future (so it can never be predicted). A world model that encodes it wastes capacity on it and compares
observation and goal partly on two unrelated random patterns.

Two layouts, chosen by the spec given to train.py (`distractor=<spec>`) and eval.py (`+distractor=<spec>`):

  28    corner   a 28-px square in the top-right corner filled with a 4x4 block pattern of random colours.
                 Always in the same place, so it is trivially ignorable: this isolates whether the training
                 objective REWARDS encoding noise. (TwoRoom: the agent's centre is inside that square in ~0.2%
                 of reset frames; no square of this size is completely agent-free.)
  s12   scatter  12 cells of the 14-px grid (the ViT's patch grid: 16x16 cells at 224 px), at positions redrawn
                 for every frame, each filled with a random grey level. A noisy observation: the noise cannot be
                 ignored by position and has to be told apart from the scene. Cells on or next to the agent are
                 never noised, and the noise is grey so it cannot be mistaken for the (red) agent.

Both are applied as the last image step, on the ImageNet-normalised float image `[..., 3, H, W]`, identically in
training (dataset transform) and evaluation (observation and goal transform).

The scatter layout finds the agent from the pixels (TwoRoom draws it as a red blob on white): a cell is protected
if any of its pixels is redder than `RED` or it touches such a cell. In an environment without a red agent this
rule protects red objects instead, which is not what one wants: use the corner layout there.
"""
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RED = 0.04   # R - max(G, B) in [0, 1] above which a pixel counts as agent (its blob is 0.14 at 14 px, 0.01 at 21 px)
CELL = 14    # scatter grid, in pixels


class NoisePatch:
    """Callable on an ImageNet-normalised float image `[..., 3, H, W]`; every leading index is one frame."""

    def __init__(self, spec=28, grid=4):
        spec = str(spec)
        assert not is_wood(spec) and not is_rect(spec), f"distractor spec {spec!r} is not per-frame noise: use EpisodeWood / EdgeRects"
        self.scatter = spec.startswith("s")
        self.n = int(spec[1:] if self.scatter else spec)  # scatter: cells per frame; corner: side in px
        self.grid, self.spec = int(grid), spec
        assert self.n > 0, f"bad distractor spec {spec!r}: use e.g. 28 (corner, px) or s12 (scatter, cells)"

    def __call__(self, x):
        # Global torch RNG on purpose: DataLoader workers are seeded differently by PyTorch, whereas a generator
        # stored on this object would be copied into every worker and give them identical noise sequences.
        # Draws on x's device, so train.py's gpu_aug can run it on the batch on the GPU (CUDA RNG there).
        lead, (h, w), dev = x.shape[:-3], x.shape[-2:], x.device
        mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
        x = x.clone()
        flat = x.reshape(-1, 3, h, w)  # a copy if x is not contiguous, so it is written back below
        n = flat.shape[0]
        if not self.scatter:
            s, cell = self.n, math.ceil(self.n / self.grid)
            colours = (torch.rand(n, 3, self.grid, self.grid, device=dev) - mean) / std  # one pattern per frame, RGB in [0, 1]
            flat[..., :s, w - s:] = colours.repeat_interleave(cell, 2).repeat_interleave(cell, 3)[:, :, :s, :s].to(x.dtype)
        else:
            gh, gw = h // CELL, w // CELL
            rgb = flat[..., : gh * CELL, : gw * CELL].float() * std + mean
            red = rgb[:, 0] - torch.maximum(rgb[:, 1], rgb[:, 2])  # [n, H, W]
            agent = F.max_pool2d(red[:, None], CELL) > RED          # [n, 1, gh, gw]: cells holding agent pixels
            protected = F.max_pool2d(agent.float(), 3, 1, 1).flatten(1) > 0  # ... and the cells touching them
            score = torch.rand(n, gh * gw, device=dev).masked_fill(protected, -1.0)
            chosen = torch.zeros(n, gh * gw, dtype=torch.bool, device=dev).scatter_(1, score.topk(self.n, 1).indices, True)
            chosen &= ~protected  # only matters if fewer than n cells are free
            mask = chosen.view(n, 1, gh, gw).repeat_interleave(CELL, 2).repeat_interleave(CELL, 3)
            grey = torch.rand(n, 1, gh, gw, device=dev).repeat_interleave(CELL, 2).repeat_interleave(CELL, 3)
            noise = ((grey - mean) / std).to(x.dtype)  # the same grey level on the three channels
            flat[..., : gh * CELL, : gw * CELL] = torch.where(mask, noise, flat[..., : gh * CELL, : gw * CELL])
        return flat.reshape(x.shape)

    def __repr__(self):
        return f"NoisePatch({self.spec!r})"


# ---------------------------------------------------------------------------------------------------------------
# Static background: content that is fixed within an episode and differs between episodes.
#
# The noise above is redrawn for every frame, so it cannot be predicted from the previous step and any latent
# prediction loss pushes against encoding it. A background that stays put is the opposite case: it is perfectly
# predictable in time (so a score of what is learnable about z_{t+1} from (z_t, a_t) rewards encoding it) yet says
# nothing about the task. This is MotionJEPA's distractor protocol (Karmann et al., arXiv 2609.23881; planning code
# github.com/vivoTechResearch/motionjepa, MIT licence, wood_augmentation.py), re-implemented here on raw uint8
# frames with the same crop hash, masks and thresholds, so numbers are comparable with theirs (LeWM on Cube: 43.6%
# with the 25-step goal). Every episode gets one 224x224 crop of a wood photograph, at an offset hashed from the
# episode number and a seed; wherever a frame shows background, the crop is shown instead:
#
#   wood          background = near-white pixels (all channels >= 245): TwoRoom, Push-T
#   wood<name>    background = pixels within 8 grey levels of <name>_static_background.npy, the per-pixel median
#                 frame of the dataset (-1 marks pixels that never count): woodcube, woodreacher
#                 (the training script turns DISTRACTOR=wood into these on Cube and Reacher)
#
# The mask is recomputed for every frame from the frame itself, so the agent, the objects and their shadows stay.
# train.py applies it to the dataset frames (distractor=wood) and eval.py to the planner's observations and goal
# image (+distractor=wood), with the same crop for both because they come from the same episode. The three asset
# files are fetched by scripts/download_wood_assets_rorqual.sh into $STABLEWM_HOME/assets/wood (or $EPIWM_WOOD_DIR).


def is_wood(spec):
    return str(spec).startswith("wood")


def is_rect(spec):
    return str(spec).startswith("rect")


def assets_dir(assets=None):
    return Path(assets or os.environ.get("EPIWM_WOOD_DIR") or Path(os.environ.get("STABLEWM_HOME", ".")) / "assets" / "wood")


def background_mask(frames, bg, tol=8):
    """Boolean `[..., H, W]`: True where a channels-last uint8 frame is within `tol` grey levels of the static
    background `bg` (int16 `[h, w, 3]`, negative where undefined: never background). `bg` is resized to the frame
    by nearest neighbour if needed, as upstream does."""
    h, w = frames.shape[-3:-1]
    if bg.shape[:2] != (h, w):
        bg = bg[np.rint(np.linspace(0, bg.shape[0] - 1, h)).astype(int)[:, None],
                np.rint(np.linspace(0, bg.shape[1] - 1, w)).astype(int)[None]]
    return (bg >= 0).all(-1) & (np.abs(frames.astype(np.int16) - bg).max(-1) <= tol)


def static_background(name, assets=None):
    """MotionJEPA's `<name>_static_background.npy`: what each pixel of that environment's frames shows when nothing
    is in front of it (int16 `[H, W, 3]`, negative where there is no such value). cube, reacher."""
    path = assets_dir(assets) / f"{name}_static_background.npy"
    assert path.exists(), f"{path.name} missing; run scripts/download_wood_assets_rorqual.sh on a login node (looked in {path.parent})"
    return np.load(path, allow_pickle=False).astype(np.int16)


class EpisodeWood:
    """Callable on raw uint8 frames, numpy or torch, channels last `[..., H, W, 3]` or first `[..., 3, H, W]`.

    `episode` is one episode number for the whole array, or one per entry of the first axis.
    """

    WHITE, TOLERANCE = 245, 8   # MotionJEPA's white_threshold and background_tolerance

    def __init__(self, spec="wood", seed=0, assets=None):
        from PIL import Image

        spec = str(spec)
        assert is_wood(spec) and (spec == "wood" or spec[4:].isalnum()), f"bad distractor spec {spec!r}: use wood or wood<name> (e.g. woodcube)"
        root = assets_dir(assets)
        assert (root / "wood_texture.png").exists(), f"wood_texture.png missing; run scripts/download_wood_assets_rorqual.sh on a login node (looked in {root})"
        with Image.open(root / "wood_texture.png") as im:
            self.texture = np.asarray(im.convert("RGB"))
        self.background = None if spec == "wood" else static_background(spec[4:], assets)
        self.spec, self.seed = spec, int(seed)

    def origin(self, episode, h, w):
        """Top-left corner of this episode's crop (MotionJEPA's hash, in 64-bit unsigned arithmetic)."""
        m, e, s = 2**64, int(episode), self.seed
        th, tw = self.texture.shape[:2]
        assert th >= h and tw >= w, f"wood texture {tw}x{th} is smaller than the frame {w}x{h}"
        x = ((e * 1103515245 + s * 12345 + 1013904223) % m) % (tw - w + 1)
        y = ((e * 214013 + s * 2531011 + 1376312589) % m) % (th - h + 1)
        return x, y

    def mask(self, frames):
        """Boolean `[..., H, W]`: True where a channels-last uint8 frame shows background."""
        if self.background is None:
            return (frames >= self.WHITE).all(-1)
        return background_mask(frames, self.background, self.TOLERANCE)

    def __call__(self, frames, episode):
        is_tensor = hasattr(frames, "numpy")
        x = frames.numpy() if is_tensor else np.asarray(frames)
        assert x.dtype == np.uint8, f"EpisodeWood expects raw uint8 frames, got {x.dtype}"
        first = x.shape[-1] != 3  # channels first
        assert x.shape[-3 if first else -1] == 3, f"expected [..., H, W, 3] or [..., 3, H, W], got {x.shape}"
        if first:
            x = np.moveaxis(x, -3, -1)
        h, w = x.shape[-3:-1]
        ids = np.asarray(episode).reshape(-1)
        assert len(ids) in (1, x.shape[0]), f"{len(ids)} episode numbers for {x.shape[0]} entries"
        if len(ids) == 1:
            ox, oy = self.origin(ids[0], h, w)
            crop = self.texture[oy:oy + h, ox:ox + w]
        else:  # one crop per entry of the first axis, broadcast over the axes in between
            crop = np.stack([self.texture[oy:oy + h, ox:ox + w] for ox, oy in (self.origin(i, h, w) for i in ids)])
            crop = crop.reshape(len(ids), *([1] * (x.ndim - 4)), h, w, 3)
        out = np.where(self.mask(x)[..., None], crop, x)
        if first:
            out = np.moveaxis(out, -1, -3)
        out = np.ascontiguousarray(out)
        if is_tensor:
            return torch.from_numpy(out)
        return out

    def __repr__(self):
        return f"EpisodeWood({self.spec!r}, seed={self.seed})"


class WoodFrames:
    """Dataset-sample transform for train.py: the sample's frames get the wood crop of the sample's episode.

    Goes first in the transform chain, on the raw uint8 frames, so that training sees exactly what eval.py's
    planner sees (the same function on the simulator's raw frames). `column` is the dataset's episode-number
    column (ep_idx or episode_idx), which train.py adds to the loaded keys.
    """

    def __init__(self, wood, column):
        self.wood, self.column = wood, column

    def __call__(self, sample):
        sample["pixels"] = self.wood(sample["pixels"], int(sample[self.column].reshape(-1)[0]))
        return sample


# ---------------------------------------------------------------------------------------------------------------
# Stale noise: a TRAINING AUGMENTATION against static content (evaluation never applies it).
#
# The latent-dynamics score pays for anything in z_{t+1} that is predictable from (z_t, a_t), and nothing is more
# predictable than content that never changes, so a static background outbids the state (see EpisodeWood above).
# Per-frame noise is the opposite: neither the prediction loss nor the score has any use for it. This transform
# turns the first kind into the second. Within one training sample (a window of T frames of one episode) a pixel
# of a frame is "static" if it shows what that pixel shows most often in the window (StaleNoise.static). On each
# frame, independently, with probability `p`, every static pixel is overwritten by a noise field: one random grey
# level per 14-px cell, redrawn for every frame, as in NoisePatch's scatter layout. The other pixels (whatever
# moved, where it is NOW) are kept.
#
#   * Whole frames, not a share of cells, by default (`cells=1`): one visible corner of a wood crop is enough to
#     tell which crop it is, so hiding cells independently would leave the background's identity readable on
#     every frame. `cells<1` hides that fraction of the 14-px cells instead, for comparison.
#   * With p < 1 the model still sees clean frames, which is what it gets at evaluation. On the others the static
#     content is gone, so anything the encoder keeps about it cannot be predicted across the two kinds of frame.
#   * "Static" means static within the window (T frames at the dataset's frameskip), not irrelevant: an object at
#     rest is hidden exactly like the background (in the released Cube data the cube does not move in 39% of the
#     4-frame windows). That is the price of deciding from the pixels alone.
#   * A uniformly coloured object that covers a pixel in exactly half of the frames cannot be told from the
#     background there; such pixels are noised in every frame (a small bite out of the object where its positions
#     overlap). Shaded objects, such as TwoRoom's agent, do not have this problem.


class StaleNoise:
    """Dataset-sample transform for train.py: raw uint8 frames of one window, `[T, H, W, 3]` or `[T, 3, H, W]`,
    numpy or torch. Goes after WoodFrames and before the image preprocessor."""

    TOL = 8   # grey levels; the same tolerance EpisodeWood uses for "shows the background"

    def __init__(self, p=0.5, cells=1.0, tol=TOL, key="pixels"):
        self.p, self.cells, self.tol, self.key = float(p), float(cells), int(tol), key
        assert 0 < self.p <= 1, f"stale_noise is a probability per frame in (0, 1], got {p}"
        assert 0 < self.cells <= 1, f"stale_cells is a fraction of the cells in (0, 1], got {cells}"

    def static(self, x):
        """Boolean `[T, H, W]` for channels-last uint8 frames: True where a frame shows what the pixel usually shows.

        Two frames agree at a pixel if all channels are within `tol`. A frame is static at a pixel if at least one
        other frame agrees with it there and no frame has more agreeing frames. So a pixel the agent crosses in
        two of four frames is static in the two background frames (which agree with each other) and not in the two
        agent frames (which show different parts of the agent), and nothing about where the agent was or will be
        is left visible on a noised frame. A per-pixel median fails exactly there and leaves a trail.
        """
        v = x.astype(np.int16)
        agree = (np.abs(v[:, None] - v[None]).max(-1) <= self.tol)   # [T, T, H, W], True on the diagonal
        support = agree.sum(1)                                       # frames agreeing with frame t, itself included
        return (support >= 2) & (support == support.max(0))

    def __call__(self, sample):
        frames = sample[self.key]
        is_tensor = hasattr(frames, "numpy")
        x = frames.numpy() if is_tensor else np.asarray(frames)
        assert x.dtype == np.uint8 and x.ndim == 4, f"StaleNoise expects raw uint8 frames [T, ...], got {x.dtype} {x.shape}"
        first = x.shape[-1] != 3  # channels first
        if first:
            x = np.moveaxis(x, 1, -1)
        t, h, w = x.shape[:3]
        gh, gw = -(-h // CELL), -(-w // CELL)
        # global torch RNG, as in NoisePatch: DataLoader workers are seeded differently by PyTorch
        hide = (torch.rand(t) < self.p).numpy()                                    # which frames are noised
        chosen = (torch.rand(t, gh, gw) < self.cells).numpy() & hide[:, None, None]  # ... and which of their cells
        grey = torch.randint(0, 256, (t, gh, gw), dtype=torch.uint8).numpy()
        rows, cols = np.arange(h) // CELL, np.arange(w) // CELL                     # pixel -> cell
        mask = chosen[:, rows][:, :, cols] & self.static(x)
        out = np.where(mask[..., None], grey[:, rows][:, :, cols][..., None], x)
        if first:
            out = np.moveaxis(out, -1, 1)
        out = np.ascontiguousarray(out)
        sample[self.key] = torch.from_numpy(out) if is_tensor else out
        return sample

    def __repr__(self):
        return f"StaleNoise(p={self.p}, cells={self.cells}, tol={self.tol})"



# ---------------------------------------------------------------------------------------------------------------
# Moving distractors: CF-JEPA's sliding rectangles (Byrd, Wright & Ha 2026, arXiv:2610.00727, Sec. IV-A).
#
# Their text: rectangles "with a single randomly chosen color which are placed outward from a randomly chosen edge
# of the image frame. Each distractor is 49 pixels long perpendicular to the edge of the 224 x 224 image and the
# width is a random value chosen in the range [18, 36] pixels. By default, two rectangles are used [...]. Each
# rectangle moves along the image edge with a constant random velocity in the range [3, 18] pixels/step. The
# affected area of the frame is chosen such that the task is not occluded". Models are trained on frames with the
# distractors and evaluated with the same number of them. No code is public; what the text leaves open was
# settled as follows, from their Fig. 3 where it shows it:
#
#   * One set of rectangles per EPISODE (edge, width, colour, start, velocity), a deterministic function of
#     (seed, episode id), and the position a function of the frame's step index within the episode. Training
#     windows, the first observation of an evaluation, the frames the simulator renders afterwards and the goal
#     image are then all consistent: each shows the rectangles where they are at ITS OWN step. The goal image is
#     25 steps ahead of the start, so its rectangles are elsewhere; a model that encodes them sees a goal it
#     cannot reach.
#   * "step" is one environment step, i.e. one dataset frame (spec rect2). The model sees every 5th frame, so a
#     rectangle moves 15-90 px between the frames of a training window. Spec rect2s5 reads it as one model step
#     instead (3-18 px between the frames the model sees): slower, more persistent distractors.
#   * A rectangle that runs off the end of its edge re-enters at the other end, split across the two ends while
#     it crosses (visible in their Fig. 3, Cube panel). Direction is random.
#   * Colours are drawn from the green-to-teal family that all eight rectangles of their Fig. 3 belong to
#     (G 140-230, R from 30 to at most G - 40, B from 15 to at most G + 10), not from all RGB.
#   * "Not occluded": in the datasets used here the task does enter the 49-px band along the edges (TwoRoom's
#     agent has its centre there in a quarter of the frames; Reacher's arm or target is there in half of them),
#     so the rectangles are drawn UNDER the task, by a rule per environment (RECT_ENVS):
#       tworoom  the agent is pure red blended into white, so its opacity can be read off the frame as
#                (R - max(G, B)) / 255 and the agent re-composited over the rectangle. Walls are covered, as in
#                their figure.
#       reacher  the arena floor is blue (R - B between -94 and -48 over the dataset's frames) and the arm is
#                yellow to orange (R > B), so the arm's opacity is taken as (R - B + 45) / 40, clipped to 0..1,
#                and the frame's own pixel is kept in front at that opacity. (The dataset renders no target.)
#       cube     "static": whatever is not the static background is kept in front, as it is. The background is
#                the one woodcube uses (cube_static_background.npy, the dataset's per-pixel median frame; pixels
#                within 8 grey levels of it count as background, pixels where it is undefined never do), so the
#                rectangles cover exactly the pixels that woodcube would cover with wood: the arm, the cube and
#                their shadows stay in front. Needs scripts/download_wood_assets_rorqual.sh.
#       pusht    "white": whatever is not near-white (any channel < 245) is kept in front, as it is: the
#                complement of the wood mask, so the agent and the T stay in front.
#     Other environments need their own entry (Scene has no static background yet).

RECT_ENVS = {"tworoom": "red", "reacher": "warm", "cube": "static", "pusht": "white"}


def rect_env(name):
    """The RECT_ENVS key for a dataset file or environment id (tworoom.h5, /tmp/x/reacher.h5, swm/TwoRoom-v1, ...)."""
    base = Path(str(name)).name.lower()
    hits = [k for k in RECT_ENVS if k in base]
    assert len(hits) == 1, f"the sliding rectangles are set up for {sorted(RECT_ENVS)}; cannot tell which of them {name!r} is"
    return hits[0]


class EdgeRects:
    """Callable on raw uint8 frames, numpy or torch, channels last `[n, H, W, 3]` or first `[n, 3, H, W]`.

    `episode` and `step` are one value for all frames or one per frame. spec: rect<N> or rect<N>s<stride>, N
    rectangles moving v px per `stride` dataset frames (stride 1 = per environment step). `env` (a RECT_ENVS key,
    see `rect_env`) selects what stays in front of the rectangles.
    """

    DEPTH, WIDTH, SPEED = 49, (18, 36), (3.0, 18.0)   # px into the frame; px along the edge; px per step

    def __init__(self, spec="rect2", seed=0, env="tworoom", assets=None):
        body = str(spec)[len("rect"):]
        assert is_rect(spec) and body and body.replace("s", "", 1).isdigit(), f"distractor spec {spec!r}: expected rect<N> or rect<N>s<stride>"
        n, _, stride = body.partition("s")
        self.n, self.stride, self.seed, self.spec = int(n), int(stride or 1), int(seed), str(spec)
        assert self.n >= 1 and self.stride >= 1, spec
        assert env in RECT_ENVS, f"the sliding rectangles are set up for {sorted(RECT_ENVS)}, not {env!r}"
        self.env, self.keep = env, RECT_ENVS[env]
        # "static": the environment's static background (int16 [h, w, 3], negative where undefined)
        self.background = static_background(env, assets) if self.keep == "static" else None

    def front_alpha(self, frame):
        """(alpha [H, W, 1] float32 in 0..1, front [H, W, 3] float32): what is kept in front of the rectangles of a
        channels-last uint8 frame, and at what opacity."""
        if self.keep == "red":     # the agent, at its opacity, as pure red
            alpha = (frame[..., :1].astype(np.float32) - frame[..., 1:].max(-1, keepdims=True)).clip(0, 255) / 255.0
            return alpha, np.broadcast_to(np.array([255.0, 0.0, 0.0], np.float32), frame.shape)
        if self.keep == "warm":    # whatever is not the blue floor, as it is
            alpha = ((frame[..., :1].astype(np.float32) - frame[..., 2:] + 45.0) / 40.0).clip(0, 1)
        elif self.keep == "static":  # whatever is not the static background, as it is
            alpha = (~background_mask(frame, self.background, EpisodeWood.TOLERANCE))[..., None].astype(np.float32)
        else:                      # "white": whatever is not near-white, as it is
            alpha = (frame < EpisodeWood.WHITE).any(-1, keepdims=True).astype(np.float32)
        return alpha, frame.astype(np.float32)

    def rects(self, episode, size=224):
        """The episode's rectangles: rows of (edge 0-3 = top, bottom, left, right; width; start; velocity; r, g, b)."""
        g = np.random.default_rng([self.seed, int(episode), 91])
        green = g.integers(140, 231, self.n)
        red = g.integers(30, np.minimum(150, green - 40) + 1)
        blue = g.integers(15, np.minimum(200, green + 10) + 1)
        return np.stack([g.integers(0, 4, self.n), g.integers(self.WIDTH[0], self.WIDTH[1] + 1, self.n),
                         g.uniform(0, size, self.n), g.uniform(*self.SPEED, self.n) * g.choice([-1.0, 1.0], self.n),
                         red, green, blue], 1)

    def draw(self, frame, episode, step):
        """One channels-last uint8 frame -> a new frame with the episode's rectangles where they are at `step`."""
        h, w = frame.shape[:2]
        assert h == w, "EdgeRects assumes square frames"
        alpha, front = self.front_alpha(frame)
        out = frame.copy()
        along = np.arange(w)
        for edge, width, start, vel, *colour in self.rects(episode, w):
            pos = (start + vel * step / self.stride) % w
            cover = ((along - int(round(pos))) % w) < int(width)          # wraps around the end of the edge
            band = slice(0, self.DEPTH) if edge in (0, 2) else slice(h - self.DEPTH, h)
            region = (band, cover) if edge < 2 else (cover, band)         # top/bottom: rows = band; left/right: cols = band
            a = alpha[region]
            out[region] = np.rint(a * front[region] + (1 - a) * np.array(colour, np.float32)).astype(np.uint8)
        return out

    def __call__(self, frames, episode, step):
        is_tensor = hasattr(frames, "numpy")
        x = frames.numpy() if is_tensor else np.asarray(frames)
        assert x.dtype == np.uint8 and x.ndim == 4, f"EdgeRects expects raw uint8 frames [n, ...], got {x.dtype} {x.shape}"
        first = x.shape[-1] != 3
        if first:
            x = np.moveaxis(x, 1, -1)
        ep = np.broadcast_to(np.asarray(episode).reshape(-1), len(x))
        st = np.broadcast_to(np.asarray(step).reshape(-1), len(x))
        out = np.stack([self.draw(f, e, s) for f, e, s in zip(x, ep, st)])
        if first:
            out = np.moveaxis(out, -1, 1)
        out = np.ascontiguousarray(out)
        return torch.from_numpy(out) if is_tensor else out


class RectFrames:
    """Dataset-sample transform for train.py: first in the chain, on the raw uint8 frames of one window, which the
    sample must carry together with its episode column and `step_idx` (one value per frame)."""

    def __init__(self, rects, column):
        self.rects, self.column = rects, column

    def __call__(self, sample):
        steps = np.asarray(sample["step_idx"]).reshape(-1)
        sample["pixels"] = self.rects(sample["pixels"], int(np.asarray(sample[self.column]).reshape(-1)[0]), steps)
        return sample
