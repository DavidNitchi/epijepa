"""The latent space as a map (TwoRoom): does the embedding lay the frames out by where the agent is?

Random dataset frames are encoded by each checkpoint, exactly as the planner sees them (eval-mode model,
ImageNet-normalised 224-px frame, optionally with the noise distractor), and every frame is coloured by the agent's
TRUE position, which the model never sees. Three figures, same layout (one row per condition, one column per
model, plus the true floor plan on the left):

  latent_map_probe.png   a linear read-out of (x, y) from the embedding, fitted on half of the frames and drawn for
                         the other half. If position is linearly decodable this reproduces the floor plan.
  latent_map_cost.png    the planner's view: every frame drawn at its true position and coloured by its latent
                         distance to one fixed goal frame (the star). The planner moves downhill on exactly this
                         quantity, so a good latent gives a smooth bowl around the goal; noise that leaks into the
                         latent shows up as speckle, because every frame and the goal carry their own noise draw.
  latent_map_pca.png     the first two principal components of the embeddings. Unsupervised: shows how the latent
                         arranges the rooms, which need not look like the floor plan even when position is decodable.

and latent_map_metrics.json / the printed table: position R^2 of the read-out on held-out frames, `dist_rho` (rank
correlation between latent distance and true distance to the goal), the share of variance in the first two
components, the effective rank, and for noisy conditions `noise_r2`: how well the same kind of read-out recovers
WHERE the noise was (noised cells per image quadrant). 0 means the latent carries nothing about the noise. latent_map_data.npz keeps the plotted coordinates so the figures can be restyled offline.

  python analysis/latent_map.py --runs "Clean/Frame score=tw_frame_s3072" \\
      "Scattered noise/Frame score=tw_frame_s3072_noises12@s12" ...
A spec is  Row/Column=run[@distractor][:checkpoint file].  The run is a folder under $STABLEWM_HOME/checkpoints;
without a checkpoint name the highest weights_step*.pt (or weights.pt) is used; @s12 / @28 draws the distractor
of worldmodel/distractor.py on the frames (use the one the model was trained with). A missing checkpoint leaves
its panel empty. Runs on a GPU in about a minute; on CPU it takes a few minutes per model.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # worldmodel/: module.ProjectorBN (named in checkpoint configs), distractor
import stable_worldmodel as swm  # noqa: E402
from distractor import CELL, IMAGENET_MEAN, IMAGENET_STD, NoisePatch  # noqa: E402

MEAN, STD = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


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


def load_frames(h5, n, seed):
    with h5py.File(h5, "r") as f:
        key = "pos_agent" if "pos_agent" in f else "proprio"
        rows = np.sort(np.random.default_rng(seed).choice(len(f[key]), min(n, len(f[key])), replace=False))
        return f["pixels"][rows], f[key][rows][:, :2].astype(np.float64), key


@torch.no_grad()
def encode(model, pixels, noise, device, batch, seed):
    """Embeddings [N, D]; for a noisy condition also the number of noised cells in each image quadrant [N, 4]."""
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


def r2_score(y, pred):
    return 1 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0).clamp_min(1e-12)


def ridge(a, y, lam):
    ym = y.mean(0)
    w = torch.linalg.solve(a.T @ a + lam * len(a) * torch.eye(a.shape[1], dtype=a.dtype), a.T @ (y - ym))
    return lambda b: b @ w + ym


def readout(z, y):
    """Ridge read-out of y from standardised z, fitted on even rows; predictions and R^2 on odd rows.

    The ridge strength is picked on a split of the fitting rows, so a target the latent does not contain gets an
    R^2 near 0 instead of a large negative number from overfitting 192 inputs."""
    tr, te = slice(0, None, 2), slice(1, None, 2)
    mu, sd = z[tr].mean(0), z[tr].std(0).clamp_min(1e-8)
    a, b = (z[tr] - mu) / sd, (z[te] - mu) / sd
    lam = max((1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
              key=lambda l: float(r2_score(y[tr][1::2], ridge(a[0::2], y[tr][0::2], l)(a[1::2])).mean()))
    pred = ridge(a, y[tr], lam)(b)
    return pred, r2_score(y[te], pred)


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


def colours(pos, lo, hi):
    """A 2-D colour key: left-right runs blue to red, top-bottom adds green, so every position has its own colour."""
    t = np.clip((pos - lo) / (hi - lo), 0, 1)
    return np.stack([0.15 + 0.8 * t[:, 0], 0.15 + 0.7 * t[:, 1], 0.95 - 0.8 * t[:, 0]], 1)


def figure(kind, rows, cols, results, pos, goal, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
                title(ax, col, f"position R² {r['pos_r2']:.3f}{extra}")
            else:
                c = r["cost"] / np.quantile(r["cost"], 0.99)  # per-panel scale: the planner only compares within a model
                order = np.argsort(-c)                         # draw the nearest frames last
                ax.scatter(pos[order, 0], pos[order, 1], c=c[order], cmap="viridis_r", vmin=0, vmax=1, s=9, linewidths=0)
                ax.plot(*pos[goal], marker="*", ms=17, mfc="white", mec="black", mew=1.2)
                floor(ax)
                title(ax, col, f"latent vs true distance: ρ = {r['dist_rho']:.2f}")
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(dict(pca="First two principal components of the latent, coloured by true agent position",
                      probe="Agent position read out linearly from the latent (held-out frames), coloured by true position",
                      cost="Latent distance to the goal frame, drawn at each frame's true position (yellow = near, dark = far)")[kind],
                 fontsize=11.5)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="Row/Column=run[@distractor][:checkpoint]")
    ap.add_argument("--h5", default=None, help="dataset (default $STABLEWM_HOME/datasets/tworoom.h5)")
    ap.add_argument("--n", type=int, default=3000, help="random frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--goal", type=float, nargs=2, default=(0.78, 0.25), metavar=("X", "Y"),
                    help="goal for the cost figure, as fractions of the position range (default: upper part of the right room)")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--out", default=str(HERE / "latent_map"))
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h5 = a.h5 or os.path.join(os.environ["STABLEWM_HOME"], "datasets", "tworoom.h5")
    pixels, pos, key = load_frames(h5, a.n, a.seed)
    target = pos.min(0) + np.asarray(a.goal) * (pos.max(0) - pos.min(0))
    goal = int(((pos - target) ** 2).sum(1).argmin())  # the sampled frame closest to the requested goal position
    print(f"{len(pixels)} frames from {h5} (position = '{key}'), device {device}, goal frame at {pos[goal].round(1)}", flush=True)

    specs = [parse(s) for s in a.runs]
    rows, cols = list(dict.fromkeys(s["row"] for s in specs)), list(dict.fromkeys(s["col"] for s in specs))
    results, table, models = {}, [], {}
    for s in specs:
        ckpt = find_checkpoint(s["run"], s["ckpt"])
        if ckpt is None:
            print(f"SKIP {s['spec']}: no checkpoint under $STABLEWM_HOME/checkpoints/{s['run']}", flush=True)
            continue
        if ckpt not in models:
            models[ckpt] = swm.wm.utils.load_pretrained(ckpt).to(device).eval().requires_grad_(False)
        z, quads = encode(models[ckpt], pixels, s["noise"], device, a.batch, a.seed)
        r = analyse(z, torch.from_numpy(pos), quads, goal)
        results[(s["row"], s["col"])] = r
        table.append(dict(row=s["row"], col=s["col"], checkpoint=ckpt, distractor=s["noise"] or "",
                          **{k: v for k, v in r.items() if k not in ("pca", "pred", "cost")}))
        print(f"{s['row'][:22]:22s} {s['col'][:26]:26s} {ckpt:44s} pos R2 {r['pos_r2']:.3f}  dist rho {r['dist_rho']:.2f}  "
              f"PC1-2 var {r['var_pc12']:.2f}  erank {r['erank']:5.1f}" + (f"  noise R2 {r['noise_r2']:.3f}" if "noise_r2" in r else ""), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("probe", "cost", "pca"):
        figure(kind, rows, cols, results, pos, goal, out / f"latent_map_{kind}.png")
    json.dump(table, open(out / "latent_map_metrics.json", "w"), indent=1)
    np.savez_compressed(out / "latent_map_data.npz", pos=pos, goal=goal,
                        **{f"{k}|{r}|{c}": v[k] for (r, c), v in results.items() for k in ("pca", "pred", "cost")})
    print(f"wrote {out}/latent_map_{{probe,cost,pca}}.png, latent_map_metrics.json, latent_map_data.npz")


if __name__ == "__main__":
    main()
