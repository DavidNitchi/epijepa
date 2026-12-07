"""Distractors. NoisePatch: part of every frame replaced by unpredictable content (a "noisy TV"), described below.
EpisodeWood (second half of this file): the background replaced by content that is fixed within an episode.
StaleNoise (end of this file) is not a distractor but a training augmentation against the second kind.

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
        assert not is_wood(spec), f"distractor spec {spec!r} is a static background: use EpisodeWood, not NoisePatch"
        self.scatter = spec.startswith("s")
        self.n = int(spec[1:] if self.scatter else spec)  # scatter: cells per frame; corner: side in px
        self.grid, self.spec = int(grid), spec
        assert self.n > 0, f"bad distractor spec {spec!r}: use e.g. 28 (corner, px) or s12 (scatter, cells)"

    def __call__(self, x):
        # Global torch RNG on purpose: DataLoader workers are seeded differently by PyTorch, whereas a generator
        # stored on this object would be copied into every worker and give them identical noise sequences.
        lead, (h, w) = x.shape[:-3], x.shape[-2:]
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        x = x.clone()
        flat = x.reshape(-1, 3, h, w)  # a copy if x is not contiguous, so it is written back below
        n = flat.shape[0]
        if not self.scatter:
            s, cell = self.n, math.ceil(self.n / self.grid)
            colours = (torch.rand(n, 3, self.grid, self.grid) - mean) / std  # one pattern per frame, RGB in [0, 1]
            flat[..., :s, w - s:] = colours.repeat_interleave(cell, 2).repeat_interleave(cell, 3)[:, :, :s, :s].to(x.dtype)
        else:
            gh, gw = h // CELL, w // CELL
            rgb = flat[..., : gh * CELL, : gw * CELL].float() * std + mean
            red = rgb[:, 0] - torch.maximum(rgb[:, 1], rgb[:, 2])  # [n, H, W]
            agent = F.max_pool2d(red[:, None], CELL) > RED          # [n, 1, gh, gw]: cells holding agent pixels
            protected = F.max_pool2d(agent.float(), 3, 1, 1).flatten(1) > 0  # ... and the cells touching them
            score = torch.rand(n, gh * gw).masked_fill(protected, -1.0)
            chosen = torch.zeros(n, gh * gw, dtype=torch.bool).scatter_(1, score.topk(self.n, 1).indices, True)
            chosen &= ~protected  # only matters if fewer than n cells are free
            mask = chosen.view(n, 1, gh, gw).repeat_interleave(CELL, 2).repeat_interleave(CELL, 3)
            grey = torch.rand(n, 1, gh, gw).repeat_interleave(CELL, 2).repeat_interleave(CELL, 3)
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
#
# The mask is recomputed for every frame from the frame itself, so the agent, the objects and their shadows stay.
# train.py applies it to the dataset frames (distractor=wood) and eval.py to the planner's observations and goal
# image (+distractor=wood), with the same crop for both because they come from the same episode. The three asset
# files are fetched by scripts/download_wood_assets_rorqual.sh into $STABLEWM_HOME/assets/wood (or $EPIWM_WOOD_DIR).


def is_wood(spec):
    return str(spec).startswith("wood")


class EpisodeWood:
    """Callable on raw uint8 frames, numpy or torch, channels last `[..., H, W, 3]` or first `[..., 3, H, W]`.

    `episode` is one episode number for the whole array, or one per entry of the first axis.
    """

    WHITE, TOLERANCE = 245, 8   # MotionJEPA's white_threshold and background_tolerance

    def __init__(self, spec="wood", seed=0, assets=None):
        from PIL import Image

        spec = str(spec)
        assert is_wood(spec) and (spec == "wood" or spec[4:].isalnum()), f"bad distractor spec {spec!r}: use wood or wood<name> (e.g. woodcube)"
        root = Path(assets or os.environ.get("EPIWM_WOOD_DIR") or Path(os.environ.get("STABLEWM_HOME", ".")) / "assets" / "wood")
        hint = f"missing; run scripts/download_wood_assets_rorqual.sh on a login node (looked in {root})"
        assert (root / "wood_texture.png").exists(), f"wood_texture.png {hint}"
        with Image.open(root / "wood_texture.png") as im:
            self.texture = np.asarray(im.convert("RGB"))
        self.background = None
        if spec != "wood":
            path = root / f"{spec[4:]}_static_background.npy"
            assert path.exists(), f"{path.name} {hint}"
            self.background = np.load(path, allow_pickle=False).astype(np.int16)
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
        bg, (h, w) = self.background, frames.shape[-3:-1]
        if bg.shape[:2] != (h, w):  # nearest-neighbour resize, as upstream
            bg = bg[np.rint(np.linspace(0, bg.shape[0] - 1, h)).astype(int)[:, None],
                    np.rint(np.linspace(0, bg.shape[1] - 1, w)).astype(int)[None]]
        return (bg >= 0).all(-1) & (np.abs(frames.astype(np.int16) - bg).max(-1) <= self.TOLERANCE)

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
