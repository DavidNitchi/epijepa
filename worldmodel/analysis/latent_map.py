"""The latent space as a map (TwoRoom): does the embedding lay the frames out by where the agent is?

Random dataset frames are encoded by each checkpoint, exactly as the planner sees them (eval-mode model,
ImageNet-normalised 224-px frame, optionally with a distractor), and every frame is coloured by the agent's TRUE
position, which the model never sees. Three figures, same layout (one row per condition, one column per model,
plus the true floor plan on the left):

  latent_map_probe.png   a linear read-out of (x, y) from the embedding, fitted on half of the frames and drawn for
                         the other half. If position is linearly decodable this reproduces the floor plan.
  latent_map_cost.png    the planner's view: every frame drawn at its true position and coloured by its latent
                         distance to one fixed goal frame (the star). The planner moves downhill on exactly this
                         quantity, so a good latent gives a smooth bowl around the goal; a distractor that leaks
                         into the latent shows up as speckle, because every frame and the goal carry their own draw.
  latent_map_pca.png     the first two principal components of the embeddings. Unsupervised: shows how the latent
                         arranges the rooms, which need not look like the floor plan even when position is decodable.

and latent_map_metrics.json / the printed table: position R^2 of the read-out on held-out frames, `dist_rho` (rank
correlation between latent distance and true distance to the goal), the share of variance in the first two
components, the effective rank, and for the per-frame noise `noise_r2`: how well the same kind of read-out recovers
WHERE the noise was (noised cells per image quadrant). 0 means the latent carries nothing about the noise.
latent_map_data.npz keeps the plotted coordinates so the figures can be restyled offline.

Sliding rectangles (@rect2, distractor.EdgeRects, CF-JEPA's moving distractors). They are drawn on the raw frames
from the frame's episode and step, as in training, with --rect-seed (use the runs' training seed). For every panel
shown them, the evidence that the latent does or does not carry them:

  rect_sens       the SAME frames encoded twice, under the rectangles of two different (episode, step) draws:
                  E|z(x, r1) - z(x, r2)|^2 / E|z(x) - z(x')|^2, how far the rectangles alone move a frame in the
                  latent relative to the distance between two different frames. 0 = invariant. This is the
                  distance the planner compares, so it needs no probe.
  clean_shift     the same ratio between the frame with and without the rectangles.
  rect_where_r2   linear read-out of where the rectangles are now: the covered share of 16 stretches along each edge
  rect_which_r2   ... and of which rectangles the episode has: per edge, presence and colour (fixed per episode)
  (--mlp-probe)   the same two with a 2-layer MLP instead of ridge (`*_mlp`), against "the probe was too weak"
Read-outs and decoder are fitted on frames of one half of the episodes and judged on the other half: an
episode fixes its rectangles, so on shared episodes they could recall them from the agent's position alone.
A row `(pixels 32x32)` gives the same numbers computed on the downsampled frames themselves: the ceiling, i.e. how
much of it is in the image at all. latent_map_distractor.png draws them side by side.

--decoder-steps N (> 0) also fits, per rectangle panel, a small decoder (imagined_rollout.fit_decoder) from the
latent to the frame WITH its rectangles, on --decoder-frames other frames, and draws the map frames from their
latents: latent_map_decoded.png. `rect_recon` and `agent_recon` are 1 - mse(decoded, truth) / mse(mean frame,
truth) over the rectangles' pixels and over the agent's: 1 = drawn exactly, 0 = no better than the average frame.
A latent without the rectangles can still draw the agent (agent_recon high) but not the rectangles (rect_recon ~ 0).

  python analysis/latent_map.py --runs "Clean/Frame score=tw_frame_s3072" \\
      "Scattered noise/Frame score=tw_frame_s3072_noises12@s12" "Rectangles/Act=tw_latent_act_s3072_w1_ho_noiserect2@rect2" ...
A spec is  Row/Column=run[@distractor][:checkpoint file].  The run is a folder under $STABLEWM_HOME/checkpoints;
without a checkpoint name the highest weights_step*.pt (or weights.pt) is used; @s12 / @28 draws the per-frame
noise and @rect2 the sliding rectangles of worldmodel/distractor.py on the frames (use the one the model was trained
with, or show a clean model a distractor as a control). A missing checkpoint leaves its panel empty. Runs on a GPU
in about a minute; on CPU it takes a few minutes per model, more with rectangles (three encodings per panel).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (compression filters of the dataset)
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # worldmodel/: module.ProjectorBN (named in checkpoint configs), distractor
import stable_worldmodel as swm  # noqa: E402
from distractor import CELL, IMAGENET_MEAN, IMAGENET_STD, EdgeRects, NoisePatch, is_rect, rect_env  # noqa: E402

MEAN, STD = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
BINS = 16          # stretches per edge in the rectangles' "where" target (14 px each at 224 px)
PIX = 32           # side of the downsampled frames used as the pixel ceiling
STRIP = 6          # frames drawn in latent_map_decoded.png


def parse(spec):
    m = re.fullmatch(r"(?:(?P<row>[^/=]*)/)?(?P<col>[^=]+)=(?P<run>[^@:]+)(?:@(?P<noise>[^:]+))?(?::(?P<ckpt>.+))?", spec)
    assert m, f"bad spec {spec!r}: expected Row/Column=run[@distractor][:checkpoint]"
    return dict(m.groupdict(), row=m["row"] or "", spec=spec)


def find_checkpoint(run, ckpt):
    d = Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / run
    if ckpt:
        return f"{run}/{ckpt}" if (d / ckpt).exists() else None
    steps = sorted(d.glob("weights_step*.pt"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if steps:
        return f"{run}/{steps[-1].name}"
    return f"{run}/weights.pt" if (d / "weights.pt").exists() else None


def fitting_half(ep, seed):
    """True for the episodes on the FITTING side of the episode split (about half of them, fixed by `seed`).

    Everything about the rectangles is fitted on frames of these episodes and judged on frames of the others: an
    episode fixes its rectangles, and the agent's position within a few frames can identify the episode, so a
    read-out or decoder fitted and judged on the same episodes could recall the rectangles through the position
    alone, from a latent that carries nothing about them."""
    ep = np.asarray(ep).astype(np.int64)
    return np.random.default_rng([seed, 17]).random(int(ep.max()) + 1)[ep] < 0.5


def split_order(ep, seed):
    """Row order for `readout`'s even/odd split such that the even (fitting) rows are from fitting_half episodes
    and the odd (judged) rows from the others; the larger side is cut to the size of the smaller."""
    half = fitting_half(ep, seed)
    fit, judge = np.nonzero(half)[0], np.nonzero(~half)[0]
    m = min(len(fit), len(judge))
    return np.stack([fit[:m], judge[:m]], 1).ravel()


def load_frames(h5, n, seed, n_fit=0):
    """n random frames (the map) and n_fit further frames from fitting_half episodes, none of them among the first
    (the decoder's fitting set).

    Each is a dict: pixels uint8 [N, H, W, 3], pos [N, 2], and ep / step, the dataset's episode and step_idx columns
    that the rectangles are drawn from (None if the file has no such column)."""
    with h5py.File(h5, "r") as f:
        key = "pos_agent" if "pos_agent" in f else "proprio"
        ep_key = next((c for c in ("ep_idx", "episode_idx") if c in f), None)
        total = len(f[key])
        rows = [np.sort(np.random.default_rng(seed).choice(total, min(n, total), replace=False))]
        if n_fit:
            assert ep_key, "the decoder's episode split needs the dataset's episode column"
            rest = np.setdiff1d(np.nonzero(fitting_half(f[ep_key][:].reshape(-1), seed))[0], rows[0])
            rows.append(np.sort(np.random.default_rng(seed + 1).choice(rest, min(n_fit, len(rest)), replace=False)))
        sets = [dict(pixels=f["pixels"][r], pos=f[key][r][:, :2].astype(np.float64),
                     ep=f[ep_key][r].reshape(-1) if ep_key else None,
                     step=f["step_idx"][r].reshape(-1) if "step_idx" in f else None) for r in rows]
    return sets[0], (sets[1] if n_fit else None), key


@torch.no_grad()
def encode(model, pixels, noise, device, batch, seed):
    """Embeddings [N, D] of uint8 frames [N, H, W, 3]; with per-frame noise also the noised cells per quadrant [N, 4]."""
    patch = NoisePatch(noise) if noise else None
    torch.manual_seed(seed)  # the same noise draws for every model of a condition
    zs, quads = [], []
    for i in range(0, len(pixels), batch):
        x = (torch.from_numpy(pixels[i:i + batch]).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
        if patch:
            xn = patch(x)
            cells = (xn != x).any(1)[:, : x.shape[-2] // CELL * CELL, : x.shape[-1] // CELL * CELL]
            cells = cells.reshape(len(x), cells.shape[1] // CELL, CELL, cells.shape[2] // CELL, CELL).any(4).any(2).float()
            h, w = cells.shape[1] // 2, cells.shape[2] // 2
            quads.append(torch.stack([cells[:, :h, :w].sum((1, 2)), cells[:, :h, w:].sum((1, 2)),
                                      cells[:, h:, :w].sum((1, 2)), cells[:, h:, w:].sum((1, 2))], 1))
            x = xn
        zs.append(model.encode({"pixels": x[:, None].to(device)})["emb"][:, 0].float().cpu())
    return torch.cat(zs).double(), (torch.cat(quads).double() if quads else None)


# ------------------------------------------------------------------------------------------------- read-outs
def r2_score(y, pred):
    return 1 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0).clamp_min(1e-12)


def pooled_r2(y, pred):
    """Variance-weighted R^2 over all target columns: 1 - total residual / total variance. A column that hardly
    varies (an edge stretch the rectangles almost never cover) weighs as little as it varies, instead of
    dominating a mean of per-column R^2."""
    return 1 - float(((y - pred) ** 2).sum()) / max(float(((y - y.mean(0)) ** 2).sum()), 1e-12)


def ridge(a, y, lam):
    ym = y.mean(0)
    w = torch.linalg.solve(a.T @ a + lam * len(a) * torch.eye(a.shape[1], dtype=a.dtype), a.T @ (y - ym))
    return lambda b: b @ w + ym


def readout(z, y, score=lambda y, p: float(r2_score(y, p).mean())):
    """Ridge read-out of y from standardised z, fitted on even rows; predictions and R^2 on odd rows.

    The ridge strength is picked on a split of the fitting rows (by `score`), so a target the latent does not
    contain gets an R^2 near 0 instead of a large negative number from overfitting 192 inputs."""
    tr, te = slice(0, None, 2), slice(1, None, 2)
    mu, sd = z[tr].mean(0), z[tr].std(0).clamp_min(1e-8)
    a, b = (z[tr] - mu) / sd, (z[te] - mu) / sd
    lam = max((1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
              key=lambda l: score(y[tr][1::2], ridge(a[0::2], y[tr][0::2], l)(a[1::2])))
    pred = ridge(a, y[tr], lam)(b)
    return pred, r2_score(y[te], pred)


def readout_r2(z, y):
    """Pooled held-out R^2 of the ridge read-out of a multi-column target (see pooled_r2)."""
    pred, _ = readout(z, y, score=pooled_r2)
    return pooled_r2(y[1::2], pred)


def mlp_r2(z, y, steps=3000, seed=0):
    """The same split and pooled R^2 as `readout_r2`, with a 2-layer MLP; early stopping on a fifth of the fitting rows."""
    torch.manual_seed(seed)
    z, y = z.float(), y.float()
    tr, te = torch.arange(0, len(z), 2), torch.arange(1, len(z), 2)
    va, tr = tr[: len(tr) // 5], tr[len(tr) // 5:]
    z = z[:, z[tr].std(0) > 1e-4]  # inputs constant on the fitting rows (pixels the rectangles never reached there)
    mu, sd, ym, ys = z[tr].mean(0), z[tr].std(0), y[tr].mean(0), y[tr].std(0).clamp_min(1e-6)
    zn, yn = ((z - mu) / sd).clamp(-10, 10), (y - ym) / ys  # clamped: a value rare on the fitting rows cannot blow up
    net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256),
                              torch.nn.GELU(), torch.nn.Linear(256, y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, state = float("inf"), None
    for step in range(steps):
        i = tr[torch.randint(len(tr), (min(256, len(tr)),))]
        loss = ((net(zn[i]) - yn[i]) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 100 == 99:
            with torch.no_grad():
                v = float(((net(zn[va]) - yn[va]) ** 2).mean())
            if v < best:
                best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return pooled_r2(y[te].double(), (net(zn[te]) * ys + ym).double())


def spearman(a, b):
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def analyse(z, pos, quads, goal):
    zc = z - z.mean(0)
    u, s, _ = torch.linalg.svd(zc, full_matrices=False)
    p = s / s.sum()
    pred, r2 = readout(z, pos)
    cost = ((z - z[goal]) ** 2).sum(1)  # what the planner minimises: squared latent distance to the goal frame
    keep = torch.arange(len(z)) != goal
    out = dict(pca=(u[:, :2] * s[:2]).numpy(), pred=pred.numpy(), cost=cost.numpy(),
               pos_r2=float(r2.mean()), pos_r2_xy=[float(v) for v in r2],
               dist_rho=spearman(cost[keep], ((pos - pos[goal]) ** 2).sum(1)[keep]),
               var_pc12=float((s[:2] ** 2).sum() / (s ** 2).sum()), erank=float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())))
    if quads is not None:
        out["noise_r2"] = float(readout(z, quads)[1].mean())
    return out


# ------------------------------------------------------------------------------------------- sliding rectangles
def derangement(n, seed):
    """A permutation without fixed points (one cycle through a random order)."""
    order = np.random.default_rng(seed).permutation(n)
    perm = np.empty(n, int)
    perm[order] = np.roll(order, 1)
    return perm


def rect_targets(rects, ep, step, size):
    """What each frame's rectangles are, with the arithmetic of EdgeRects.draw.

      where [N, 4*BINS]  per edge (top, bottom, left, right), the covered share of each of BINS stretches along it:
                         where the rectangles are now. Needs no ordering of the rectangles.
      which [N, 16]      per edge, whether it has a rectangle (1) and its colour (3, the mean if several): which
                         rectangles the episode has, fixed for the whole episode, like a background.
      mask  [N, H, W]    the pixels they cover."""
    assert size % BINS == 0, f"frame size {size} is not a multiple of {BINS}"
    along = np.arange(size)
    where = np.zeros((len(ep), 4, size), bool)
    which = np.zeros((len(ep), 4, 4))
    mask = np.zeros((len(ep), size, size), bool)
    for i, (e, s) in enumerate(zip(ep, step)):
        for edge, width, start, vel, *colour in rects.rects(e, size):
            edge = int(edge)
            cover = ((along - int(round((start + vel * s / rects.stride) % size))) % size) < int(width)
            band = slice(0, rects.DEPTH) if edge in (0, 2) else slice(size - rects.DEPTH, size)
            where[i, edge] |= cover
            which[i, edge] += [1.0, *(np.asarray(colour) / 255)]
            if edge < 2:
                mask[i, band, cover] = True
            else:
                mask[i, cover, band] = True
    count = which[..., :1]
    which = np.concatenate([np.minimum(count, 1), which[..., 1:] / np.maximum(count, 1)], -1)
    where = where.reshape(len(ep), 4, BINS, size // BINS).mean(-1)
    return torch.from_numpy(where.reshape(len(ep), -1)), torch.from_numpy(which.reshape(len(ep), -1)), mask


def draw_rects(rects, d, perm=None):
    """d's frames with the rectangles drawn; with `perm`, the rectangles of the frames `perm` instead (other
    episodes and steps: the same scenes under different rectangles)."""
    assert d["ep"] is not None and d["step"] is not None, "the rectangles need the dataset's episode and step_idx columns"
    ep, step = (d["ep"], d["step"]) if perm is None else (d["ep"][perm], d["step"][perm])
    return rects(d["pixels"], ep, step)


def pixel_features(pixels, batch=500):
    """The frames themselves, downsampled to PIX x PIX, as [N, 3*PIX*PIX] float64: the ceiling of the read-outs."""
    out = [F.interpolate(torch.from_numpy(pixels[i:i + batch]).permute(0, 3, 1, 2).float() / 255, size=(PIX, PIX),
                         mode="area").flatten(1) for i in range(0, len(pixels), batch)]
    return torch.cat(out).double()


def rect_metrics(z, z_other, z_clean, where, which, perm, order, mlp):
    """z: frames with their rectangles; z_other: the same frames with the rectangles of `perm`; z_clean: no
    rectangles. The read-outs use the rows in `order` (split_order: fitted and judged on different episodes)."""
    spread = float(((z - z[perm]) ** 2).sum(1).mean())  # two different frames, both with rectangles
    zo, wo, co = z[order], where[order], which[order]
    out = dict(rect_sens=float(((z - z_other) ** 2).sum(1).mean()) / spread,
               clean_shift=float(((z - z_clean) ** 2).sum(1).mean()) / spread,
               rect_where_r2=readout_r2(zo, wo), rect_which_r2=readout_r2(zo, co))
    if mlp:
        out.update(rect_where_r2_mlp=mlp_r2(zo, wo), rect_which_r2_mlp=mlp_r2(zo, co))
    return out


def small(pixels, size, batch=500):
    """uint8 [N, H, W, 3] -> uint8 [N, 3, size, size], the decoder's target resolution."""
    out = [(F.interpolate(torch.from_numpy(pixels[i:i + batch]).permute(0, 3, 1, 2).float() / 255, size=(size, size),
                          mode="bilinear", antialias=True).clamp(0, 1) * 255).round().byte() for i in range(0, len(pixels), batch)]
    return torch.cat(out)


def recon(dec, truth, mean, region):
    """1 - mse(decoded, truth) / mse(mean frame, truth) over the pixels of `region` [N, S, S]."""
    d, t, m = (torch.as_tensor(np.ascontiguousarray(v)).float() for v in (dec, truth, mean))
    reg = torch.as_tensor(region)[..., None].float()
    return float(1 - (((d - t) ** 2) * reg).sum() / (((m - t) ** 2) * reg).sum().clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------------ figures
def colours(pos, lo, hi):
    """A 2-D colour key: left-right runs blue to red, top-bottom adds green, so every position has its own colour."""
    t = np.clip((pos - lo) / (hi - lo), 0, 1)
    return np.stack([0.15 + 0.8 * t[:, 0], 0.15 + 0.7 * t[:, 1], 0.95 - 0.8 * t[:, 0]], 1)


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def figure(kind, rows, cols, results, pos, goal, out):
    plt = plt_()
    lo, hi = pos.min(0), pos.max(0)
    pad = 0.08 * (hi - lo)
    fig, axes = plt.subplots(len(rows), len(cols) + 1, figsize=(3.0 * (len(cols) + 1), 3.25 * len(rows) + 0.5),
                             squeeze=False, constrained_layout=True)

    def floor(ax):  # axes in the image's coordinates (y down), same limits in every floor-plan panel
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(hi[1] + pad[1], lo[1] - pad[1]); ax.set_aspect("equal")

    def title(ax, name, detail=""):
        ax.set_title(name + ("\n" + detail if detail else ""), fontsize=9.5, linespacing=1.35)

    for i, row in enumerate(rows):
        ax = axes[i, 0]
        ax.scatter(pos[:, 0], pos[:, 1], c=colours(pos, lo, hi), s=5, linewidths=0)
        floor(ax)
        if kind == "cost":
            ax.plot(*pos[goal], marker="*", ms=17, mfc="white", mec="black", mew=1.2)
            title(ax, "True agent position", "star = the goal frame")
        else:
            title(ax, "True agent position", "(the colour key)")
        ax.set_ylabel(row, fontsize=12, fontweight="bold")
        for j, col in enumerate(cols):
            ax, r = axes[i, j + 1], results.get((row, col))
            if r is None:
                ax.text(0.5, 0.5, "no checkpoint", ha="center", va="center", color="0.5", transform=ax.transAxes)
                title(ax, col)
            elif kind == "pca":
                ax.scatter(r["pca"][:, 0], r["pca"][:, 1], c=colours(pos, lo, hi), s=5, linewidths=0)
                title(ax, col, f"PC1-2: {100 * r['var_pc12']:.0f}% of variance, rank {r['erank']:.0f}")
            elif kind == "probe":
                ax.scatter(r["pred"][:, 0], r["pred"][:, 1], c=colours(pos[1::2], lo, hi), s=7, linewidths=0)
                floor(ax)
                extra = f", noise R² {max(r['noise_r2'], 0):.2f}" if "noise_r2" in r else ""
                extra += f"\nrectangles: where R² {max(r['rect_where_r2'], 0):.2f}" if "rect_where_r2" in r else ""
                title(ax, col, f"position R² {r['pos_r2']:.3f}{extra}")
            else:
                c = r["cost"] / np.quantile(r["cost"], 0.99)  # per-panel scale: the planner only compares within a model
                order = np.argsort(-c)                         # draw the nearest frames last
                ax.scatter(pos[order, 0], pos[order, 1], c=c[order], cmap="viridis_r", vmin=0, vmax=1, s=9, linewidths=0)
                ax.plot(*pos[goal], marker="*", ms=17, mfc="white", mec="black", mew=1.2)
                floor(ax)
                extra = f"\nrectangles move it {r['rect_sens']:.2f} (0 = invariant)" if "rect_sens" in r else ""
                title(ax, col, f"latent vs true distance: ρ = {r['dist_rho']:.2f}{extra}")
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(dict(pca="First two principal components of the latent, coloured by true agent position",
                      probe="Agent position read out linearly from the latent (held-out frames), coloured by true position",
                      cost="Latent distance to the goal frame, drawn at each frame's true position (yellow = near, dark = far)")[kind],
                 fontsize=11.5)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def distractor_figure(panels, ceilings, out):
    """Bars per panel shown the rectangles: how far they move the latent, and how much of them a read-out recovers."""
    plt = plt_()
    names = [f"{r}\n{c}" for (r, c) in panels]
    x = np.arange(len(panels))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(max(8, 1.3 * len(panels)) * 2, 4.6), constrained_layout=True)
    for ax, keys, labels, ttl in ((a1, ("rect_sens", "clean_shift"), ("other rectangles", "no rectangles"),
                                   "How far the rectangles alone move a frame in the latent\n(relative to the distance between two different frames; 0 = invariant)"),
                                  (a2, ("rect_where_r2", "rect_which_r2"), ("where they are (R²)", "which they are (R²)"),
                                   "How much of the rectangles a linear read-out recovers from the latent\n(held-out frames; dashed = the same read-out from the 32x32 pixels)")):
        wid = 0.8 / len(keys)
        for k, (key, lab) in enumerate(zip(keys, labels)):
            vals = [max(panels[p].get(key, np.nan), 0) if key.endswith("r2") else panels[p].get(key, np.nan) for p in panels]
            bars = ax.bar(x + (k - (len(keys) - 1) / 2) * wid, vals, wid, label=lab, color=("#3b6fb6", "#e0a030")[k])
            ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=1)
            ref = [ceilings.get(panels[p]["distractor"], {}).get(key) for p in panels]  # the pixels' value, same frames
            for xi, rv in zip(x, ref):
                if rv is not None and np.isfinite(rv):
                    ax.hlines(rv if not key.endswith("r2") else max(rv, 0), xi - 0.4 + k * wid, xi - 0.4 + (k + 1) * wid,
                              colors=("#1d3f73", "#8a5a10")[k], linestyles="dashed", linewidth=1.3)
        ax.set_xticks(x, names, fontsize=8)
        ax.set_title(ttl, fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    a2.set_ylim(0, 1.08)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def decoded_figure(shown, decoded, out):
    """Rows = frames; columns = the frame the models were shown, then each panel's decoding of its latent."""
    plt = plt_()
    cols = [("Shown to the models", "(with its rectangles)", shown)] + [
        (c, f"{r}\nrect {m['rect_recon']:.2f}, agent {m['agent_recon']:.2f}", d) for (r, c), (d, m) in decoded.items()]
    n = len(shown)
    fig, axes = plt.subplots(n, len(cols), figsize=(1.9 * len(cols), 1.9 * n + 0.6), squeeze=False, constrained_layout=True)
    for j, (name, sub, imgs) in enumerate(cols):
        for i in range(n):
            axes[i, j].imshow(imgs[i]); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[0, j].set_title(f"{name}\n{sub}", fontsize=8, linespacing=1.3)
    fig.suptitle("Each latent drawn by a decoder trained to reproduce the frame WITH its rectangles (other episodes).\n"
                 "A latent without them cannot put them in the right place: rect / agent = share of the error over the "
                 "rectangles' / agent's pixels removed, against the mean frame (1 = exact, 0 = none)", fontsize=9.5)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="Row/Column=run[@distractor][:checkpoint]")
    ap.add_argument("--h5", default=None, help="dataset (default $STABLEWM_HOME/datasets/tworoom.h5)")
    ap.add_argument("--n", type=int, default=3000, help="random frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--goal", type=float, nargs=2, default=(0.78, 0.25), metavar=("X", "Y"),
                    help="goal for the cost figure, as fractions of the position range (default: upper part of the right room)")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--rect-seed", type=int, default=3072, help="seed of the sliding rectangles (the runs' training seed)")
    ap.add_argument("--mlp-probe", action="store_true", help="also read the rectangles out with a 2-layer MLP")
    ap.add_argument("--decoder-steps", type=int, default=0, help="train a latent -> frame-with-rectangles decoder (0 = off)")
    ap.add_argument("--decoder-frames", type=int, default=6000, help="frames the decoder is fitted on (not among the map's)")
    ap.add_argument("--decoder-size", type=int, default=96, help="side of the decoded image, a multiple of 16")
    ap.add_argument("--out", default=str(HERE / "latent_map"))
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h5 = a.h5 or os.path.join(os.environ["STABLEWM_HOME"], "datasets", "tworoom.h5")
    specs = [parse(s) for s in a.runs]
    rect_specs = list(dict.fromkeys(s["noise"] for s in specs if s["noise"] and is_rect(s["noise"])))
    decode = a.decoder_steps > 0 and bool(rect_specs)
    data, fit, key = load_frames(h5, a.n, a.seed, a.decoder_frames if decode else 0)
    pixels, pos, n = data["pixels"], data["pos"], len(data["pixels"])
    target = pos.min(0) + np.asarray(a.goal) * (pos.max(0) - pos.min(0))
    goal = int(((pos - target) ** 2).sum(1).argmin())  # the sampled frame closest to the requested goal position
    print(f"{n} frames from {h5} (position = '{key}'), device {device}, goal frame at {pos[goal].round(1)}", flush=True)

    # the frames as each condition shows them, drawn once and shared by every model
    perm = derangement(n, a.seed)
    if rect_specs:
        assert data["ep"] is not None, "the rectangles need the dataset's episode column"
        order, judged = split_order(data["ep"], a.seed), ~fitting_half(data["ep"], a.seed)
    views, rect, ceilings, table = {"clean": pixels}, {}, {}, []
    for spec in rect_specs:
        rects = EdgeRects(spec, seed=a.rect_seed, env=rect_env(h5))
        views[spec], views[spec + "~"] = draw_rects(rects, data), draw_rects(rects, data, perm)
        where, which, mask = rect_targets(rects, data["ep"], data["step"], pixels.shape[1])
        rect[spec] = dict(rects=rects, where=where, which=which, mask=mask)
        px = pixel_features(views[spec])
        ceilings[spec] = rect_metrics(px, pixel_features(views[spec + "~"]), pixel_features(pixels), where, which, perm, order, a.mlp_probe)
        table.append(dict(row=f"(pixels {PIX}x{PIX})", col="", checkpoint="", distractor=spec, **ceilings[spec]))
        print(f"{'(pixels ' + str(PIX) + 'x' + str(PIX) + ')':22s} {spec:26s} " + "  ".join(f"{k} {v:.3f}" for k, v in ceilings[spec].items()), flush=True)
        if decode:
            rect[spec]["fit_view"] = draw_rects(rects, fit)
            rect[spec]["fit_img"] = small(rect[spec]["fit_view"], a.decoder_size)

    if decode:
        S = a.decoder_size
        strip = np.sort(np.random.default_rng(a.seed + 2).choice(np.nonzero(judged)[0], min(STRIP, int(judged.sum())), replace=False))
        clean_small = small(pixels, S).movedim(1, -1).numpy()
        agent = ((clean_small[..., 0].astype(np.int16) - clean_small[..., 1:].max(-1)) > 25)  # the red agent
        decoded = {}

    rows, cols = list(dict.fromkeys(s["row"] for s in specs)), list(dict.fromkeys(s["col"] for s in specs))
    results, models, cache = {}, {}, {}

    def embed(ckpt, view, noise=None):  # cached: a checkpoint shown the same frames in two rows is encoded once
        if (ckpt, view, noise) not in cache:
            cache[(ckpt, view, noise)] = encode(models[ckpt], views[view], noise, device, a.batch, a.seed)
        return cache[(ckpt, view, noise)]

    for s in specs:
        ckpt = find_checkpoint(s["run"], s["ckpt"])
        if ckpt is None:
            print(f"SKIP {s['spec']}: no checkpoint under $STABLEWM_HOME/checkpoints/{s['run']}", flush=True)
            continue
        if ckpt not in models:
            models[ckpt] = swm.wm.utils.load_pretrained(ckpt).to(device).eval().requires_grad_(False)
        spec = s["noise"]
        if spec and is_rect(spec):
            z, quads = embed(ckpt, spec)
        else:
            z, quads = embed(ckpt, "clean", spec or None)
        r = analyse(z, torch.from_numpy(pos), quads, goal)
        if spec and is_rect(spec):
            q = rect[spec]
            r.update(rect_metrics(z, embed(ckpt, spec + "~")[0], embed(ckpt, "clean")[0], q["where"], q["which"], perm, order, a.mlp_probe))
            if decode:
                from imagined_rollout import fit_decoder  # analysis/ is on sys.path when this file is run
                z_fit = encode(models[ckpt], q["fit_view"], None, device, a.batch, a.seed)[0].float()
                draw, _ = fit_decoder(z_fit, q["fit_img"], a.decoder_steps, S, device, a.seed)
                dec = draw(z.float())                                          # [N, S, S, 3] uint8
                truth = small(views[spec], S).movedim(1, -1).numpy()
                mean_img = q["fit_img"].float().mean(0).movedim(0, -1).numpy()[None]
                region = F.interpolate(torch.from_numpy(q["mask"][:, None]).float(), size=(S, S), mode="area")[:, 0].numpy() > 0.5
                j = judged                                                     # frames of episodes the decoder never saw
                r.update(rect_recon=recon(dec[j], truth[j], mean_img, region[j]), agent_recon=recon(dec[j], truth[j], mean_img, agent[j]))
                decoded[(s["row"], s["col"])] = (dec[strip], r)
        r["distractor"] = spec or ""
        results[(s["row"], s["col"])] = r
        table.append(dict(row=s["row"], col=s["col"], checkpoint=ckpt,
                          **{k: v for k, v in r.items() if k not in ("pca", "pred", "cost")}))
        extra = "".join(f"  {k} {r[k]:.3f}" for k in ("noise_r2", "rect_sens", "clean_shift", "rect_where_r2", "rect_which_r2",
                                                      "rect_where_r2_mlp", "rect_which_r2_mlp", "rect_recon", "agent_recon") if k in r)
        print(f"{s['row'][:22]:22s} {s['col'][:26]:26s} {ckpt:44s} pos R2 {r['pos_r2']:.3f}  dist rho {r['dist_rho']:.2f}  "
              f"PC1-2 var {r['var_pc12']:.2f}  erank {r['erank']:5.1f}{extra}", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("probe", "cost", "pca"):
        figure(kind, rows, cols, results, pos, goal, out / f"latent_map_{kind}.png")
    written = ["latent_map_{probe,cost,pca}.png"]
    shown_rect = {k: v for k, v in results.items() if "rect_sens" in v}
    if shown_rect:
        distractor_figure(shown_rect, ceilings, out / "latent_map_distractor.png")
        written.append("latent_map_distractor.png")
    if decode and decoded:
        first = next(iter(rect_specs))
        decoded_figure(small(views[first][strip], a.decoder_size).movedim(1, -1).numpy(), decoded, out / "latent_map_decoded.png")
        written.append("latent_map_decoded.png")
    json.dump(table, open(out / "latent_map_metrics.json", "w"), indent=1)
    np.savez_compressed(out / "latent_map_data.npz", pos=pos, goal=goal,
                        **{f"{k}|{r}|{c}": v[k] for (r, c), v in results.items() for k in ("pca", "pred", "cost")})
    print(f"wrote {out}/: {', '.join(written)}, latent_map_metrics.json, latent_map_data.npz")


if __name__ == "__main__":
    main()
