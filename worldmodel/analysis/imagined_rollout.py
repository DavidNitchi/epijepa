"""Imagined rollouts: what does the world model think happens next, and is it right?

Every model is shown the first `context` frames of a dataset window (3 by default, as in training; the planner
starts from 1), is given the actions that were actually taken, and rolls its predictor forward `horizon` steps on
its own predictions, exactly as the planner does (one step = `frameskip` = 5 environment steps). The model has no
decoder, so its imagined latents are made visible in three ways:

  state     a linear read-out of the true state (agent / gripper / block position) is fitted on REAL frames'
            latents and then applied to the IMAGINED latents: where does the model think things will be?
              rollout_<env>_paths.png        real path against each model's imagined path, a few windows
              rollout_<env>_state_error.png  position error against horizon, in the state's own units
  pixels    a small decoder (latent -> image) is trained per model on real frames' latents, with the encoder
            frozen, and then draws the imagined latents. It can only draw what the latent contains.
              rollout_<env>_decoded.mp4/.gif, rollout_<env>_decoded_filmstrip.png, rollout_<env>_pixel_error.png
  retrieval each imagined latent is replaced by the real frame whose latent is nearest, from a bank holding every
            frame of the evaluation windows (green border = as close to the truth as its neighbour in time).
              rollout_<env>.mp4/.gif, rollout_<env>_filmstrip.png, rollout_<env>_error.png

Read-out and decoder are fitted on one set of windows (--fit-windows) and everything shown or measured comes from
another (--windows), so neither has seen the frames it is judged on. In the error plots the dotted line is the
same read-out / decoder applied to the TRUE future latent (what is lost by the latent itself, not by imagining),
and the dashed grey line is the "nothing changes" baseline (stay at the last context frame).

--distractor s12 draws the noise distractor of worldmodel/distractor.py on every frame the models see (use it
with models trained that way). Read-out, decoder targets and the "Real" column stay noise-free: the question is
whether the scene survives in the latent.

The windows drawn are the ones with the most visible motion, chosen from the pixels alone (never from how well
any model does).

  python analysis/imagined_rollout.py --env cube --runs "Latent score=cube_latent_s3072" "Frame score=released_epiwm_cube"
A spec is  Label=run[:checkpoint file]  (a folder under $STABLEWM_HOME/checkpoints; default: its highest
weights_step*.pt, else weights.pt). Missing checkpoints are skipped.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import stable_pretraining as spt  # noqa: E402
import stable_worldmodel as swm  # noqa: E402
import train  # noqa: E402  (config loader; importing it runs nothing)
from distractor import IMAGENET_MEAN, IMAGENET_STD, NoisePatch  # noqa: E402
from utils import get_column_normalizer, get_img_preprocessor  # noqa: E402

DATA_CFG = dict(tworoom="tworoom", cube="ogb", pusht="pusht")
# The parts of the true state that are visible in the frame: object -> [(dataset column, index), ...]; the first
# two coordinates of each object are what the path figure draws.
OBJECTS = dict(
    tworoom=dict(unit="px", objects={"agent": [("pos_agent", 0), ("pos_agent", 1)]}),
    pusht=dict(unit="px", objects={"agent": [("state", 0), ("state", 1)], "block": [("state", 2), ("state", 3)]}),
    cube=dict(unit="m", objects={"gripper": [("proprio_effector_pos", 0), ("proprio_effector_pos", 1), ("proprio_effector_pos", 2)],
                                 "block": [("privileged_block_0_pos", 0), ("privileged_block_0_pos", 1), ("privileged_block_0_pos", 2)]}),
)
GREEN, RED, GREY = (40, 170, 80), (215, 60, 50), (150, 150, 150)
MEAN, STD = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)


# ------------------------------------------------------------------------------------------------ data and models
def find_checkpoint(run, ckpt):
    d = Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / run
    if ckpt:
        return f"{run}/{ckpt}" if (d / ckpt).exists() else None
    steps = sorted(d.glob("weights_step*.pt"), key=lambda p: int(re.search(r"(\\d+)", p.stem).group(1)))
    return f"{run}/{steps[-1].name}" if steps else (f"{run}/weights.pt" if (d / "weights.pt").exists() else None)


def build_dataset(env, h5, steps):
    """The training dataset (same frames, same action normalisation), plus the raw state columns as labels."""
    cfg = train.load_cfg([f"data={DATA_CFG[env]}"])
    dcfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    path = h5 or os.path.join(os.environ["STABLEWM_HOME"], "datasets", dcfg.pop("name").replace(".lance", ".h5"))
    dcfg.pop("name", None)
    with h5py.File(path, "r") as f:
        have = set(f.keys())
    objects = {o: cols for o, cols in OBJECTS[env]["objects"].items() if all(k in have for k, _ in cols)}
    for o in set(OBJECTS[env]["objects"]) - set(objects):
        print(f"NOTE: no state column for '{o}' in {path}; it is left out of the state read-out", flush=True)
    label_keys = sorted({k for cols in objects.values() for k, _ in cols})
    dcfg.update(num_steps=steps, keys_to_load=["pixels", "action"] + label_keys, keys_to_cache=["action"] + label_keys)
    dcfg.pop("keys_to_merge", None)
    dataset = swm.data.load_dataset(str(path), transform=None, **dcfg)
    dataset.transform = spt.data.transforms.Compose(  # labels stay in their own units: only pixels and actions are transformed
        get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size), get_column_normalizer(dataset, "action", "action"))
    return dataset, objects, int(dcfg["frameskip"]), int(cfg.history_size), path


def get_windows(dataset, idx, objects):
    items = [dataset[int(i)] for i in idx]
    pixels = torch.stack([torch.as_tensor(it["pixels"]) for it in items]).float()
    action = torch.nan_to_num(torch.stack([torch.as_tensor(it["action"]) for it in items]).float(), 0.0)
    cols = [torch.stack([torch.as_tensor(it[k]).double()[:, i] for it in items]) for cs in objects.values() for k, i in cs]
    return pixels, action, (torch.stack(cols, -1) if cols else torch.zeros(len(items), pixels.shape[1], 0, dtype=torch.double))


def to_uint8(x):  # ImageNet-normalised [..., 3, H, W] -> uint8 [..., H, W, 3]
    return ((x * STD + MEAN).clamp(0, 1) * 255).round().byte().movedim(-3, -1).numpy()


@torch.no_grad()
def embed(model, pixels, action, device, chunk=16):
    emb, act = [], []
    for i in range(0, len(pixels), chunk):
        out = model.encode({"pixels": pixels[i:i + chunk].to(device), "action": action[i:i + chunk].to(device)})
        emb.append(out["emb"].float().cpu()); act.append(out["act_emb"].float().cpu())
    return torch.cat(emb), torch.cat(act)


@torch.no_grad()
def imagine(model, emb, act, context, horizon, history, device, chunk=64):
    """Open-loop predictions [B, horizon, D] for frames context .. context+horizon-1 (indexing as in LeWM.rollout)."""
    out = []
    for i in range(0, len(emb), chunk):
        e, a = emb[i:i + chunk].to(device), act[i:i + chunk].to(device)
        z = list(e[:, :context].unbind(1))
        for t in range(horizon):
            lo = max(0, context + t - history)
            z.append(model.predict(torch.stack(z[lo:], 1), a[:, lo:context + t])[:, -1].float())
        out.append(torch.stack(z[context:], 1).cpu())
    return torch.cat(out)


# ------------------------------------------------------------------------------------------- read-out and decoder
def fit_readout(z, y):
    """Ridge map from standardised latents to state; its strength is chosen on a split of the fitting rows."""
    z, y = z.double(), y.double()
    mu, sd, ym = z.mean(0), z.std(0).clamp_min(1e-8), y.mean(0)
    a = (z - mu) / sd

    def solve(a, y, lam):
        return torch.linalg.solve(a.T @ a + lam * len(a) * torch.eye(a.shape[1], dtype=a.dtype), a.T @ (y - ym))

    def r2(lam):
        p = a[1::2] @ solve(a[0::2], y[0::2], lam) + ym
        return float((1 - ((y[1::2] - p) ** 2).sum(0) / ((y[1::2] - y[1::2].mean(0)) ** 2).sum(0).clamp_min(1e-12)).mean())

    w = solve(a, y, max((1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0), key=r2))
    return lambda q: ((q.double() - mu) / sd) @ w + ym


class Decoder(nn.Module):
    """Latent -> RGB image of side `size` (a multiple of 16). Deliberately small: it is a viewer, not a generator."""

    def __init__(self, dim, size):
        super().__init__()
        self.s0 = size // 16
        self.fc = nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, 256 * self.s0 * self.s0))
        chans, layers = (256, 128, 64, 32, 16), []
        for i, o in zip(chans[:-1], chans[1:]):
            layers += [nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Conv2d(16, 3, 3, 1, 1))

    def forward(self, z):
        return torch.sigmoid(self.net(self.fc(z).view(len(z), 256, self.s0, self.s0)))


def fit_decoder(z, target, steps, size, device, seed):
    """Train a decoder on (latent, clean frame) pairs; returns latents -> uint8 images [N, size, size, 3].

    Pixels are weighted by how far they are from the average frame, so the few pixels that move (the agent, the
    arm, the block) are not drowned out by a static background that any decoder gets right."""
    torch.manual_seed(seed)
    mu, sd = z.mean(0), z.std(0).clamp_min(1e-6)
    zn, tgt = ((z - mu) / sd).to(device), target.to(device)  # tgt uint8 [N, 3, size, size]
    dec = Decoder(z.shape[1], size).to(device)
    mean_img = tgt.float().mean(0, keepdim=True) / 255
    opt = torch.optim.AdamW(dec.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.05)
    for step in range(steps):
        i = torch.randint(len(zn), (min(256, len(zn)),), device=device)
        out, y = dec(zn[i]), tgt[i].float() / 255
        wgt = 1 + 20 * (y - mean_img).abs().mean(1, keepdim=True)
        loss = (wgt * ((out - y).abs() + (out - y).pow(2))).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    dec.eval()

    @torch.no_grad()
    def draw(q):
        q = ((q - mu) / sd).reshape(-1, z.shape[1])
        img = torch.cat([dec(q[i:i + 512].to(device)).cpu() for i in range(0, len(q), 512)])
        return (img * 255).round().byte().movedim(1, -1).numpy()

    return draw, loss.item()


# ------------------------------------------------------------------------------------------------------- drawing
def framed(img, colour, w=5):
    out = img.copy()
    out[:w], out[-w:], out[:, :w], out[:, -w:] = colour, colour, colour, colour
    return out


def font(size):
    from PIL import ImageFont
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def make_video(out, columns, show, context, horizon, frameskip, fps, S=224):
    """columns: [(title, subtitle, tile(b, t) -> uint8 [S, S, 3])]; one tile row per shown window."""
    import imageio
    from PIL import Image, ImageDraw

    head, gap = 58, 6
    W, Hh = len(columns) * S + (len(columns) + 1) * gap, head + len(show) * (S + gap) + 30
    f_big, f_small = font(19), font(14)
    clip = []
    for t in range(context + horizon):
        canvas = Image.new("RGB", (W, Hh), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for c, (title, sub, tile) in enumerate(columns):
            x0 = gap + c * (S + gap)
            d.text((x0 + S // 2, 6), title, fill=(0, 0, 0), font=f_big, anchor="ma")
            d.text((x0 + S // 2, 33), sub, fill=(90, 90, 90), font=f_small, anchor="ma")
            for r, b in enumerate(show):
                img = Image.fromarray(tile(b, t))
                canvas.paste(img if img.size == (S, S) else img.resize((S, S), Image.BICUBIC), (x0, head + r * (S + gap)))
        msg = (f"context frame {t + 1} of {context}: the model is shown this frame" if t < context
               else f"imagining step {t - context + 1} of {horizon}  (+{(t - context + 1) * frameskip} environment steps, no new frames seen)")
        d.text((W // 2, Hh - 24), msg, fill=(0, 0, 0), font=f_small, anchor="ma")
        clip += [np.asarray(canvas)] * (2 if t < context else 3)  # hold imagined steps a little longer
    clip += [clip[-1]] * 4
    if clip[0].shape[0] % 2 or clip[0].shape[1] % 2:  # libx264 needs even sizes
        clip = [np.pad(f, ((0, f.shape[0] % 2), (0, f.shape[1] % 2), (0, 0)), constant_values=255) for f in clip]
    imageio.mimsave(str(out) + ".gif", clip, duration=1.0 / fps, loop=0)
    try:
        w = imageio.get_writer(str(out) + ".mp4", fps=fps, codec="libx264", macro_block_size=1)
        for f in clip:
            w.append_data(f)
        w.close()
    except Exception as e:  # the gif is enough for slides
        print(f"mp4 not written ({type(e).__name__}: {e}); the gif is there", flush=True)


def make_filmstrip(out, columns, show, context, horizon, frameskip, caption):
    """Rows: for each shown window, one row per column of the video. Model rows are empty under the context frames."""
    plt = plt_()
    T, rows = context + horizon, len(show) * len(columns)
    fig, axes = plt.subplots(rows, T, figsize=(1.25 * T + 0.6, 1.3 * rows + 0.5), squeeze=False, constrained_layout=True)
    for r, b in enumerate(show):
        for c, (title, _, tile) in enumerate(columns):
            row = r * len(columns) + c
            for t in range(T):
                ax = axes[row, t]
                if c > 0 and t < context:
                    ax.patch.set_visible(False)  # empty and transparent, so the row's label can run across these cells
                else:
                    ax.imshow(tile(b, t))
                if row == 0:
                    ax.set_title(f"context {t + 1}" if t < context else f"+{(t - context + 1) * frameskip}", fontsize=8)
            if c == 0:
                axes[row, 0].set_ylabel("Real", fontsize=9, fontweight="bold")
            else:
                axes[row, 0].text(0.05, 0.5, f"{title}\nimagines:", transform=axes[row, 0].transAxes, ha="left", va="center",
                                  fontsize=10, clip_on=False, zorder=5).set_in_layout(False)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(caption, fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def make_paths(out, env, labels, res, lab, show, context, objects, frames_bg, unit):
    """Real path of each object against the path read out of each model's imagined latents."""
    plt = plt_()
    names = list(objects)
    fig, axes = plt.subplots(len(show), len(labels), figsize=(3.3 * len(labels), 3.4 * len(show) + 0.6), squeeze=False, constrained_layout=True)
    marks = ["o", "s", "^"]
    for r, b in enumerate(show):
        real = lab[b].numpy()  # [T, L]
        for c, name in enumerate(labels):
            ax, col = axes[r, c], 0
            if env == "tworoom":  # state is in pixel coordinates: draw on the (faded) frame the rollout starts from
                ax.imshow(frames_bg[b], extent=(0, 224, 224, 0), alpha=0.35)
            for o, obj in enumerate(names):
                n = len(objects[obj])
                tr, im = real[:, col:col + 2], res[name]["state_pred"][b][:, col:col + 2]
                im = np.concatenate([tr[context - 1:context], im])  # the imagined path starts where the context ends
                ax.plot(tr[:context, 0], tr[:context, 1], "-", color="0.55", lw=1.5, marker=marks[o], ms=3)
                ax.plot(tr[context - 1:, 0], tr[context - 1:, 1], "-", color="black", lw=2, marker=marks[o], ms=4,
                        label=f"real {obj}" if (r == 0 and c == 0) else None)
                ax.plot(im[:, 0], im[:, 1], "--", color=f"C{c}", lw=2, marker=marks[o], ms=4, mfc="white",
                        label=f"imagined {obj}" if (r == 0 and c == 0) else None)
                ax.plot(*tr[context - 1], marker="*", ms=13, color="gold", mec="black", zorder=6)
                col += n
            if env == "tworoom":
                ax.set_xlim(0, 224); ax.set_ylim(224, 0)
            else:
                ax.set_aspect("equal", adjustable="datalim"); ax.margins(0.25)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                e = res[name]["state_err"]
                ax.set_title(f"{name}\nerror at the last step: " + ", ".join(f"{k} {v[-1]:.3g} {unit}" for k, v in e.items()), fontsize=9)
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle("Where each model imagines things go (dashed) against where they went (black).\n"
                 "Star = the last frame the model saw; grey = the context before it.", fontsize=9.5)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def make_curves(out, title, labels, panels, frameskip, ylabel, log=True):
    """panels: [(panel title, {label: (imagined, floor or None)}, baseline or None)]"""
    plt = plt_()
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.9), squeeze=False, constrained_layout=True)
    for ax, (ptitle, curves, base) in zip(axes[0], panels):
        for i, name in enumerate(labels):
            y, floor = curves[name]
            x = (np.arange(len(y)) + 1) * frameskip
            ax.plot(x, y, "o-", color=f"C{i}", label=name)
            if floor is not None:
                ax.plot(x, floor, ":", color=f"C{i}", alpha=0.8)
        if base is not None:
            ax.plot((np.arange(len(base)) + 1) * frameskip, base, "--", color="0.45", label='"nothing changes"')
        ax.plot([], [], ":", color="0.3", label="same read-out on the TRUE latent")
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("environment steps imagined ahead"); ax.set_ylabel(ylabel); ax.set_title(ptitle, fontsize=10); ax.legend(fontsize=7.5)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env", default="cube", choices=list(DATA_CFG))
    ap.add_argument("--runs", nargs="+", required=True, help="Label=run[:checkpoint]")
    ap.add_argument("--h5", default=None, help="dataset file (default: the environment's file under $STABLEWM_HOME/datasets)")
    ap.add_argument("--horizon", type=int, default=8, help="imagined steps (each is `frameskip` environment steps)")
    ap.add_argument("--context", type=int, default=3, help="real frames shown first (3 = as in training, 1 = as the planner)")
    ap.add_argument("--windows", type=int, default=96, help="evaluation windows: everything shown and measured")
    ap.add_argument("--fit-windows", type=int, default=800, help="separate windows used to fit the read-out and the decoder")
    ap.add_argument("--decoder-steps", type=int, default=4000, help="training steps of the pixel decoder (0 = no decoder)")
    ap.add_argument("--decoder-size", type=int, default=96, help="side of the decoded image, a multiple of 16")
    ap.add_argument("--distractor", default="", help="noise drawn on the frames the models see, e.g. s12 (see distractor.py)")
    ap.add_argument("--show", type=int, default=3, help="windows drawn in the videos, filmstrips and path figure")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=3)
    ap.add_argument("--out", default=str(HERE / "imagined_rollout"))
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C, K, T = a.context, a.horizon, a.context + a.horizon
    dataset, objects, frameskip, history, path = build_dataset(a.env, a.h5, T)
    unit = OBJECTS[a.env]["unit"]
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(dataset), min(len(dataset), a.windows + a.fit_windows), replace=False)
    n_eval = min(a.windows, len(idx) // 2)
    idx_eval, idx_fit = np.sort(idx[:n_eval]), np.sort(idx[n_eval:])
    patch = NoisePatch(a.distractor) if a.distractor else None
    torch.manual_seed(a.seed)
    print(f"{path}: {len(idx_eval)} evaluation and {len(idx_fit)} fitting windows of {T} frames (frameskip {frameskip}), "
          f"state: {list(objects) or 'none'}, distractor: {a.distractor or 'none'}, device {device}", flush=True)

    models, labels = {}, []
    for spec in a.runs:
        m = re.fullmatch(r"(?P<label>[^=]+)=(?P<run>[^:]+)(?::(?P<ckpt>.+))?", spec)
        assert m, f"bad spec {spec!r}: expected Label=run[:checkpoint]"
        ckpt = find_checkpoint(m["run"], m["ckpt"])
        if ckpt is None:
            print(f"SKIP {spec}: no checkpoint under $STABLEWM_HOME/checkpoints/{m['run']}", flush=True)
            continue
        models[m["label"]] = (ckpt, swm.wm.utils.load_pretrained(ckpt).to(device).eval().requires_grad_(False))
        labels.append(m["label"])
    assert labels, "no checkpoint found for any run"

    # ---- fitting windows, streamed: per model the true latents; once the small clean frames and the state
    S = a.decoder_size
    fit_z, fit_img, fit_lab = {n: [] for n in labels}, [], []
    for i in range(0, len(idx_fit), 32):
        px, act, lab = get_windows(dataset, idx_fit[i:i + 32], objects)
        seen = patch(px) if patch else px
        for n in labels:
            fit_z[n].append(embed(models[n][1], seen, act, device)[0].flatten(0, 1))
        fit_lab.append(lab.flatten(0, 1))
        if a.decoder_steps:
            small = F.interpolate((px.flatten(0, 1) * STD + MEAN).clamp(0, 1), size=(S, S), mode="bilinear", antialias=True)
            fit_img.append((small * 255).round().byte())
    fit_lab = torch.cat(fit_lab) if fit_lab else None
    fit_img = torch.cat(fit_img) if fit_img else None

    # ---- evaluation windows, kept whole
    px, act, lab = get_windows(dataset, idx_eval, objects)  # lab [B, T, L]
    seen = patch(px) if patch else px
    frames, frames_seen = to_uint8(px), to_uint8(seen)       # [B, T, H, W, 3]: the clean truth, and what the models are shown
    B = len(px)
    motion = np.abs(frames[:, C:].astype(np.int16) - frames[:, C - 1:C].astype(np.int16)).mean((1, 2, 3, 4))
    show = [int(b) for b in np.argsort(-motion)[:a.show]]    # most visible motion; independent of any model
    small_true = F.interpolate((px.flatten(0, 1) * STD + MEAN).clamp(0, 1), size=(S, S), mode="bilinear", antialias=True).view(B, T, 3, S, S)
    quarter = torch.from_numpy(frames[:, :, ::4, ::4].astype(np.float32)).flatten(2)  # for the retrieval "near" test
    step_px = (quarter[:, 1:] - quarter[:, :-1]).abs().mean(-1)
    tol = torch.maximum(F.pad(step_px, (1, 0)), F.pad(step_px, (0, 1)))[:, C:]

    res, metrics = {}, []
    for n in labels:
        ckpt, model = models[n]
        emb, act_emb = embed(model, seen, act, device)       # [B, T, D]
        pred = imagine(model, emb, act_emb, C, K, history, device)
        true, last = emb[:, C:], emb[:, C - 1:C]
        scale = emb.flatten(0, 1).double().var(0).sum()
        r = dict(err=(((pred - true).double() ** 2).sum(-1).mean(0) / scale).tolist(),
                 still=(((last - true).double() ** 2).sum(-1).mean(0) / scale).tolist())
        # retrieval
        nn_ = torch.cdist(pred.flatten(0, 1).double(), emb.flatten(0, 1).double()).argmin(1).view(B, K)
        r["nn"] = nn_.numpy()
        got = quarter.flatten(0, 1)[nn_.reshape(-1)].view(B, K, -1)
        r["hit"] = ((got - quarter[:, C:]).abs().mean(-1) <= tol).numpy()
        r["near"] = r["hit"].mean(0).tolist()
        # state read-out
        if objects:
            f = fit_readout(torch.cat(fit_z[n]), fit_lab)
            sp, st = f(pred.flatten(0, 1)).view(B, K, -1), f(true.flatten(0, 1)).view(B, K, -1)
            r["state_pred"] = sp.numpy()
            r["state_err"], r["state_floor"], r["state_still"], col = {}, {}, {}, 0
            for o, cols in objects.items():
                sl = slice(col, col + len(cols)); col += len(cols)
                dist = lambda x: (x[..., sl] - lab[:, C:, sl]).norm(dim=-1).mean(0).tolist()
                r["state_err"][o], r["state_floor"][o], r["state_still"][o] = dist(sp), dist(st), dist(lab[:, C - 1:C].expand(B, K, -1))
        # pixel decoder
        if a.decoder_steps:
            draw, loss = fit_decoder(torch.cat(fit_z[n]), fit_img, a.decoder_steps, S, device, a.seed)
            dp, dt = draw(pred).reshape(B, K, S, S, 3), draw(true).reshape(B, K, S, S, 3)
            tgt = (small_true[:, C:] * 255).round().byte().movedim(2, -1).numpy()
            mse = lambda x, y: ((x.astype(np.float32) - y.astype(np.float32)) ** 2).mean((0, 2, 3, 4)) / 255 ** 2
            r["decoded"] = dp
            r["pix_err"], r["pix_floor"] = mse(dp, tgt).tolist(), mse(dt, tgt).tolist()
            r["pix_still"] = mse(np.repeat((small_true[:, C - 1:C] * 255).round().byte().movedim(2, -1).numpy(), K, 1), tgt).tolist()
        res[n] = r
        metrics.append(dict(label=n, checkpoint=ckpt, **{k: v for k, v in r.items() if k not in ("nn", "hit", "state_pred", "decoded")}))
        line = f"{n[:26]:26s} {ckpt:42s} latent err {r['err'][0]:.4f} -> {r['err'][-1]:.4f}"
        if objects:
            line += " | " + ", ".join(f"{o} err {v[0]:.3g} -> {v[-1]:.3g} {unit} (floor {r['state_floor'][o][-1]:.3g}, still {r['state_still'][o][-1]:.3g})"
                                      for o, v in r["state_err"].items())
        if a.decoder_steps:
            line += f" | pixel mse {r['pix_err'][0]:.4f} -> {r['pix_err'][-1]:.4f} (floor {r['pix_floor'][-1]:.4f}, still {r['pix_still'][-1]:.4f})"
        print(line, flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem, flat = out / f"rollout_{a.env}", frames.reshape(-1, *frames.shape[2:])
    real = ("Real", "what happened", lambda b, t: framed(frames[b, t], GREY, 2))

    def shown(b, t):  # context tile of a model column: the frame it is actually shown (with the distractor, if any)
        return framed(frames_seen[b, t], GREY, 2)

    cols = [real] + [(n, "imagined (nearest real frame)", lambda b, t, n=n: shown(b, t) if t < C else
                      framed(flat[res[n]["nn"][b, t - C]], GREEN if res[n]["hit"][b, t - C] else RED)) for n in labels]
    make_video(stem, cols, show, C, K, frameskip, a.fps)
    make_filmstrip(str(stem) + "_filmstrip.png", cols, show, C, K, frameskip,
                   "Real future and each model's imagined future, shown as the nearest real frame. Columns: environment steps ahead. "
                   "Green = as close to the truth as its neighbour in time.")
    make_curves(str(stem) + "_error.png", f"Open-loop imagination on {a.env}: error in each model's own latent", labels,
                [("Latent error / latent variance", {n: (res[n]["err"], None) for n in labels}, None),
                 ("\"nothing changes\" in the same units", {n: (res[n]["still"], None) for n in labels}, None)], frameskip, "relative error")
    if objects:
        make_paths(str(stem) + "_paths.png", a.env, labels, res, lab, show, C, objects, frames[:, C - 1], unit)
        make_curves(str(stem) + "_state_error.png", f"Imagined state against the real state on {a.env}"
                    + (f" (models see the {a.distractor} noise distractor)" if a.distractor else ""), labels,
                    [(f"{o} position error ({unit})", {n: (res[n]["state_err"][o], res[n]["state_floor"][o]) for n in labels},
                      res[labels[0]]["state_still"][o]) for o in objects], frameskip, f"mean distance to the true position ({unit})")
    if a.decoder_steps:
        cols = [real] + [(n, "imagined, drawn by a decoder", lambda b, t, n=n: shown(b, t) if t < C else res[n]["decoded"][b, t - C]) for n in labels]
        make_video(str(stem) + "_decoded", cols, show, C, K, frameskip, a.fps)
        make_filmstrip(str(stem) + "_decoded_filmstrip.png", cols, show, C, K, frameskip,
                       "Real future and each model's imagined future, drawn by a decoder trained on that model's latents of real frames. "
                       "Columns: environment steps ahead.")
        make_curves(str(stem) + "_pixel_error.png", f"Decoded imagination against the real frame on {a.env}", labels,
                    [("Pixel error of the decoded imagined frame", {n: (res[n]["pix_err"], res[n]["pix_floor"]) for n in labels},
                      res[labels[0]]["pix_still"])], frameskip, "mean squared pixel error")
    json.dump(dict(env=a.env, context=C, horizon=K, frameskip=frameskip, windows=B, fit_windows=len(idx_fit), distractor=a.distractor,
                   unit=unit, objects={o: [f"{k}[{i}]" for k, i in c] for o, c in objects.items()}, runs=metrics),
              open(str(stem) + "_metrics.json", "w"), indent=1)
    print(f"wrote {out}/rollout_{a.env}*: paths, state_error, decoded video/filmstrip, pixel_error, retrieval video/filmstrip, error, metrics")


if __name__ == "__main__":
    main()
