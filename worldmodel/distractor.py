"""Noise distractor: a small patch of every frame replaced by unpredictable content (a "noisy TV").

The patch is a `grid` x `grid` block pattern of random colours in the top-right corner, redrawn independently
for every frame. It is visible in the image (so anything that rewards keeping what is readable from the pixels
is rewarded for encoding it) but carries no information about the past or the future (so it can never be
predicted). A world model that encodes it wastes capacity on it and compares observation and goal partly on
two unrelated random patterns.

Used identically by train.py (`distractor=28`, as the last step of the dataset transform) and eval.py
(`+distractor=28`, as the last step of the observation and goal transform), i.e. always on the final
ImageNet-normalised float image `[..., 3, H, W]`.

Placement (TwoRoom, 224 px): top-right corner, rows 0-27, columns 196-223. The agent's centre is inside that
square in about 0.2% of reset frames; no square of this size is completely agent-free in TwoRoom.
"""
import math

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class NoisePatch:
    """Callable on an ImageNet-normalised float image `[..., 3, H, W]`; every leading index is one frame."""

    def __init__(self, size=28, grid=4):
        self.size, self.grid = int(size), int(grid)
        self.cell = math.ceil(self.size / self.grid)

    def __call__(self, x):
        lead, s = x.shape[:-3], self.size
        n = math.prod(lead)
        # Global torch RNG on purpose: DataLoader workers are seeded differently by PyTorch, whereas a generator
        # stored on this object would be copied into every worker and give them identical patch sequences.
        colours = torch.rand(n, 3, self.grid, self.grid)  # one independent pattern per frame, RGB in [0, 1]
        colours = (colours - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        patch = colours.repeat_interleave(self.cell, 2).repeat_interleave(self.cell, 3)[:, :, :s, :s]
        x = x.clone()
        x[..., :s, x.shape[-1] - s:] = patch.reshape(*lead, 3, s, s).to(x.dtype)
        return x

    def __repr__(self):
        return f"NoisePatch(size={self.size}, grid={self.grid})"
