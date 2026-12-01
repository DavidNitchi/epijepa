"""Noise distractor: part of every frame replaced by unpredictable content (a "noisy TV").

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
