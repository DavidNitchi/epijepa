"""The image steps of train.py's sample transform chain, run on the GPU on a whole batch (train.py gpu_aug=true).

DataLoader workers used to turn every frame into a normalised float32 image and draw the sliding rectangles with
numpy, ~7 ms of the ~11 ms a worker spent per rect2 sample, which left the H100 waiting for data most of the time
(timing_outs/). With gpu_aug the workers ship the raw uint8 frames and this module does, on the batch, after it is
on the GPU and in the same order as the CPU chain:

  1. GpuEdgeRects  distractor.EdgeRects (distractor=rect*): the same per-episode rectangles, from a table of
                   EdgeRects.rects evaluated once per episode on the CPU, drawn with the same arithmetic.
  2. preprocess    uint8 -> float / 255 -> (x - mean) / std with the dataset's ImageNet stats, resized only if the
                   frames are not img_size already (torchvision's Resize: shorter edge, bilinear, antialias).
  3. NoisePatch    distractor.NoisePatch (distractor=28 / s12), unchanged, now drawing on the batch's device.

The result equals the CPU chain's: exactly for the preprocessing; for the rectangles up to 1 grey level where the
GPU rounds a blend that lands within float error of .5 the other way; NoisePatch draws from the CUDA RNG instead
of a worker's (same distribution). test_gpu_aug.py and bench_loader.py check this. Wood and stale noise stay on
the CPU (worker side). eval.py keeps the CPU classes for the simulator's frames.
"""
import numpy as np
import torch
import torch.nn.functional as F

from distractor import RECT_ENVS, EdgeRects, EpisodeWood, NoisePatch


class GpuEdgeRects:
    """Batched `EdgeRects`: uint8 frames `[..., 3, H, W]` (channels first), one episode id per leading entry of
    `episode` (broadcast over the rest) and one step per frame."""

    def __init__(self, rects: EdgeRects, n_episodes: int):
        assert rects.keep in RECT_ENVS.values()
        self.rects, self.n_episodes = rects, int(n_episodes)
        self._tables = {}  # (size, device) -> [n_episodes, N, 7] float64: edge, width, start, velocity, r, g, b
        self._backgrounds = {}  # (h, w, device) -> [3, h, w] int16: the static background, "static" only

    def background(self, h, w, device):
        """EdgeRects.background resized to (h, w) as distractor.background_mask does it, channels first."""
        key = (h, w, str(device))
        if key not in self._backgrounds:
            bg = self.rects.background
            if bg.shape[:2] != (h, w):
                bg = bg[np.rint(np.linspace(0, bg.shape[0] - 1, h)).astype(int)[:, None],
                        np.rint(np.linspace(0, bg.shape[1] - 1, w)).astype(int)[None]]
            self._backgrounds[key] = torch.from_numpy(np.ascontiguousarray(np.moveaxis(bg, -1, 0))).to(device=device, dtype=torch.int16)
        return self._backgrounds[key]

    def table(self, size, device):
        key = (size, str(device))
        if key not in self._tables:  # EdgeRects.draw asks for the rectangles of a frame of width `size`
            t = np.stack([self.rects.rects(e, size) for e in range(self.n_episodes)])
            self._tables[key] = torch.from_numpy(t).to(device=device, dtype=torch.float64)
        return self._tables[key]

    def __call__(self, frames, episode, step):
        assert frames.dtype == torch.uint8 and frames.shape[-3] == 3, f"expected uint8 [..., 3, H, W], got {frames.dtype} {tuple(frames.shape)}"
        lead, (h, w) = frames.shape[:-3], frames.shape[-2:]
        assert h == w, "EdgeRects assumes square frames"
        dev = frames.device
        x = frames.reshape(-1, 3, h, w)
        n = x.shape[0]
        ep = torch.as_tensor(episode, device=dev).long()
        ep = ep.reshape(*ep.shape, *([1] * (len(lead) - ep.dim()))).expand(lead).reshape(n)
        st = torch.as_tensor(step, device=dev).to(torch.float64).expand(lead).reshape(n)
        assert int(ep.max()) < self.n_episodes, f"episode {int(ep.max())} beyond the {self.n_episodes} tabulated"
        params = self.table(w, dev)[ep]                                      # [n, N, 7]

        xf = x.float()
        if self.rects.keep == "red":   # the agent, at its opacity, as pure red (EdgeRects.draw)
            alpha = (xf[:, :1] - xf[:, 1:].amax(1, keepdim=True)).clamp(0, 255) / 255.0
            front = torch.tensor([255.0, 0.0, 0.0], device=dev).view(1, 3, 1, 1)
        elif self.rects.keep == "warm":  # whatever is not the blue floor, as it is
            alpha = ((xf[:, :1] - xf[:, 2:3] + 45.0) / 40.0).clamp(0, 1)
            front = xf
        elif self.rects.keep == "static":  # whatever is not the static background, as it is (distractor.background_mask)
            bg = self.background(h, w, dev)[None]
            is_bg = (bg >= 0).all(1, keepdim=True) & ((x.to(torch.int16) - bg).abs().amax(1, keepdim=True) <= EpisodeWood.TOLERANCE)
            alpha = (~is_bg).float()
            front = xf
        else:                            # "white": whatever is not near-white, as it is
            alpha = (x < EpisodeWood.WHITE).any(1, keepdim=True).float()
            front = xf
        out = x.clone()
        along = torch.arange(w, device=dev)
        rows = torch.arange(h, device=dev)
        for r in range(params.shape[1]):   # in order: a later rectangle is drawn over an earlier one
            edge, width, start, vel = params[:, r, 0], params[:, r, 1], params[:, r, 2], params[:, r, 3]
            colour = params[:, r, 4:7].float().view(n, 3, 1, 1)
            pos = torch.remainder(start + vel * st / self.rects.stride, w)                   # float64, as numpy
            cover = torch.remainder(along[None] - torch.round(pos).long()[:, None], w) < width.long()[:, None]  # [n, W]
            near = (edge == 0) | (edge == 2)                                                  # top / left band
            band = torch.where(near[:, None], rows[None] < EdgeRects.DEPTH, rows[None] >= h - EdgeRects.DEPTH)
            mask = torch.where((edge < 2)[:, None, None],                                     # top/bottom: rows = band
                               band[:, :, None] & cover[:, None, :], cover[:, :, None] & band[:, None, :])
            blend = torch.round(alpha * front + (1 - alpha) * colour).to(torch.uint8)
            out = torch.where(mask[:, None], blend, out)
        return out.reshape(frames.shape)

    def __repr__(self):
        return f"GpuEdgeRects({self.rects.spec!r}, env={self.rects.env!r}, episodes={self.n_episodes})"


def preprocess(x, mean, std, img_size):
    """uint8 `[..., 3, H, W]` -> float32, as stable_pretraining's ToImage(ImageNet) + Resize(img_size) do it."""
    lead, (h, w) = x.shape[:-3], x.shape[-2:]
    mean = torch.as_tensor(mean, dtype=torch.float32, device=x.device).view(3, 1, 1)
    std = torch.as_tensor(std, dtype=torch.float32, device=x.device).view(3, 1, 1)
    y = (x.to(torch.float32) / 255.0 - mean) / std
    if min(h, w) != img_size:  # torchvision Resize(int): the shorter edge to img_size, aspect ratio kept
        short, long = (h, w) if h <= w else (w, h)
        new_long = int(img_size * long / short)
        size = (img_size, new_long) if h <= w else (new_long, img_size)
        y = F.interpolate(y.reshape(-1, 3, h, w), size=size, mode="bilinear", antialias=True, align_corners=False)
        y = y.reshape(*lead, 3, *size)
    return y


class GpuPipeline:
    """Applied by train.py's forward() to the batch on the GPU: rectangles, preprocessing, noise patch."""

    def __init__(self, mean, std, img_size, rects=None, ep_col=None, noise=None):
        self.mean, self.std, self.img_size = tuple(float(m) for m in mean), tuple(float(s) for s in std), int(img_size)
        self.rects, self.ep_col, self.noise = rects, ep_col, noise
        assert rects is None or ep_col, "the rectangles need the episode column"

    def __call__(self, batch):
        x = batch["pixels"]
        assert x.dtype == torch.uint8, f"gpu_aug expects the workers to ship raw uint8 frames, got {x.dtype}"
        if self.rects is not None:
            ep = batch[self.ep_col]
            ep = ep.reshape(ep.shape[0], -1)[:, 0]   # one episode per window, as RectFrames reads it
            x = self.rects(x, ep, batch["step_idx"].reshape(x.shape[:-3]))
        x = preprocess(x, self.mean, self.std, self.img_size)
        if self.noise is not None:
            x = self.noise(x)
        batch["pixels"] = x
        return batch

    def __repr__(self):
        return f"GpuPipeline(rects={self.rects}, preprocess(img_size={self.img_size}), noise={self.noise})"
