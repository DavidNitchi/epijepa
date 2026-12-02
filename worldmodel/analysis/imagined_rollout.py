"""Imagined rollouts: what does the world model think happens next?

The model has no decoder, so its predictions cannot be drawn directly. Instead each predicted latent is shown as
the REAL frame whose embedding is closest to it ("retrieval"). For a set of dataset windows, every model

  1. sees the first `context` frames of the window (3 by default, as in training; the planner starts from 1),
  2. is given the actions that were actually taken, and rolls its predictor forward `horizon` steps on its own
     predictions, exactly as the planner does (one step = `frameskip` = 5 environment steps),
  3. has each imagined latent replaced by the nearest real frame from a bank holding every frame of every window
     (so the right answer is in the bank, among hundreds of wrong ones).

Outputs (in --out):
  rollout_<env>.mp4 / .gif     the real future next to each model's imagined future, a few windows stacked;
                               a green frame = the imagined latent retrieved a frame at least as close to the
                               truth as the truth's own neighbour in time (in pixels, so a look-alike frame from
                               another episode counts), red = it retrieved something else
  rollout_<env>_filmstrip.png  the same as a static strip, one column per step
  rollout_<env>_error.png      prediction error and retrieval accuracy against horizon; the dashed line is the
                               "nothing changes" baseline (keep the last context frame)
  rollout_<env>_metrics.json

The windows drawn are the ones with the most visible motion, chosen from the pixels alone (never from how well
any model does). Errors are relative: squared latent error divided by the latent's total variance, so models
with differently scaled latents are comparable (1.0 = as bad as predicting the average frame).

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

import numpy as np
import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import stable_pretraining as spt  # noqa: E402
import stable_worldmodel as swm  # noqa: E402
import train  # noqa: E402  (config loader; importing it runs nothing)
from distractor import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from utils import get_column_normalizer, get_img_preprocessor  # noqa: E402

DATA_CFG = dict(tworoom="tworoom", cube="ogb", pusht="pusht")
GREEN, RED, GREY = (40, 170, 80), (215, 60, 50), (150, 150, 150)


def find_checkpoint(run, ckpt):
    d = Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / run
    if ckpt:
        return f"{run}/{ckpt}" if (d / ckpt).exists() else None
    steps = sorted(d.glob("weights_step*.pt"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    return f"{run}/{steps[-1].name}" if steps else (f"{run}/weights.pt" if (d / "weights.pt").exists() else None)


def load_windows(env, h5, n, steps, seed):
    """n random windows of `steps` frames, preprocessed exactly as in train.py. Returns the batch and frameskip."""
    cfg = train.load_cfg([f"data={DATA_CFG[env]}"])
    dcfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    name = dcfg.pop("name").replace(".lance", ".h5")
    dcfg["num_steps"] = steps
    path = h5 or os.path.join(os.environ["STABLEWM_HOME"], "datasets", name)
    dataset = swm.data.load_dataset(str(path), transform=None, **dcfg)
    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
    transforms += [get_column_normalizer(dataset, c, c) for c in cfg.data.dataset.keys_to_load if not c.startswith("pixels")]
    dataset.transform = spt.data.transforms.Compose(*transforms)
    idx = np.sort(np.random.default_rng(seed).choice(len(dataset), min(n, len(dataset)), replace=False))
    items = [dataset[int(i)] for i in idx]
    pixels = torch.stack([torch.as_tensor(it["pixels"]) for it in items]).float()
    action = torch.nan_to_num(torch.stack([torch.as_tensor(it["action"]) for it in items]).float(), 0.0)
    print(f"{len(items)} windows of {steps} frames from {path} (frameskip {dcfg['frameskip']})", flush=True)
    return pixels, action, int(dcfg["frameskip"]), int(cfg.history_size)


@torch.no_grad()
def rollout(model, pixels, action, context, horizon, history, device, chunk=16):
    """True embeddings [B, T, D] and open-loop predictions [B, horizon, D] for frames context .. context+horizon-1."""
    embs, preds = [], []
    for i in range(0, len(pixels), chunk):
        out = model.encode({"pixels": pixels[i:i + chunk].to(device), "action": action[i:i + chunk].to(device)})
        emb, act = out["emb"].float(), out["act_emb"]
        z = list(emb[:, :context].unbind(1))
        for t in range(horizon):  # same indexing as LeWM.rollout: at most `history` latest latents and their actions
            lo = max(0, context + t - history)
            z.append(model.predict(torch.stack(z[lo:], 1), act[:, lo:context + t])[:, -1].float())
        embs.append(emb.cpu())
        preds.append(torch.stack(z[context:], 1).cpu())
    return torch.cat(embs).double(), torch.cat(preds).double()


def analyse(emb, pred, context, frames):
    B, T, D = emb.shape
    K = pred.shape[1]
    bank = emb.reshape(B * T, D)
    scale = bank.var(0).sum()  # total variance of the latent
    true = emb[:, context:context + K]
    err = ((pred - true) ** 2).sum(-1).mean(0) / scale
    still = ((emb[:, context - 1:context] - true) ** 2).sum(-1).mean(0) / scale  # "nothing changes" baseline
    nn = torch.cdist(pred.reshape(B * K, D), bank).argmin(1).view(B, K)
    nn_b, nn_t = nn // T, nn % T
    want_b, want_t = torch.arange(B)[:, None].expand(B, K), torch.arange(context, context + K)[None].expand(B, K)
    exact = (nn_b == want_b) & (nn_t == want_t)
    # "near": the retrieved frame is at least as close to the true frame, in pixels, as the true frame's own
    # neighbour in time. Counts the neighbour itself and look-alike frames from other windows.
    small = torch.from_numpy(frames[:, :, ::4, ::4].astype(np.float32)).flatten(2)       # [B, T, pixels]
    step = (small[:, 1:] - small[:, :-1]).abs().mean(-1)                                  # [B, T-1]
    tol = torch.maximum(torch.nn.functional.pad(step, (1, 0)), torch.nn.functional.pad(step, (0, 1)))[:, context:context + K]
    got = small.reshape(B * T, -1)[nn.reshape(-1)].view(B, K, -1)
    near = (got - small[:, context:context + K]).abs().mean(-1) <= tol
    return dict(err=err.tolist(), still=still.tolist(), exact=exact.double().mean(0).tolist(), near=near.double().mean(0).tolist(),
                nn=nn.numpy(), hit=near.numpy())


def to_uint8(x):  # ImageNet-normalised [..., 3, H, W] -> uint8 [..., H, W, 3]
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return ((x * std + mean).clamp(0, 1) * 255).round().byte().movedim(-3, -1).numpy()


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


def make_video(out, frames, labels, results, show, context, horizon, frameskip, fps):
    """One tile row per shown window; columns: real, then each model's imagined (retrieved) frame."""
    import imageio
    from PIL import Image, ImageDraw

    T, S = context + horizon, frames.shape[2]
    flat = frames.reshape(-1, S, S, 3)
    head, gap, cols = 58, 6, 1 + len(labels)
    W, Hh = cols * S + (cols + 1) * gap, head + len(show) * (S + gap) + 30
    f_big, f_small = font(19), font(15)
    clip = []
    for t in range(T):
        canvas = Image.new("RGB", (W, Hh), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for c, name in enumerate(["Real"] + labels):
            x0 = gap + c * (S + gap)
            d.text((x0 + S // 2, 6), name, fill=(0, 0, 0), font=f_big, anchor="ma")
            d.text((x0 + S // 2, 32), "what happened" if c == 0 else "imagined (nearest real frame)", fill=(90, 90, 90), font=f_small, anchor="ma")
        for r, b in enumerate(show):
            y0 = head + r * (S + gap)
            canvas.paste(Image.fromarray(framed(frames[b, t], GREY, 2)), (gap, y0))
            for c, name in enumerate(labels):
                if t < context:  # the model is still being shown real frames
                    tile = framed(frames[b, t], GREY, 2)
                else:
                    k = t - context
                    tile = framed(flat[results[name]["nn"][b, k]], GREEN if results[name]["hit"][b, k] else RED)
                canvas.paste(Image.fromarray(tile), (gap + (c + 1) * (S + gap), y0))
        msg = (f"context frame {t + 1} of {context}: the model sees the real frame" if t < context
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


def make_filmstrip(out, frames, labels, results, show, context, horizon, frameskip):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, flat = context + horizon, frames.reshape(-1, *frames.shape[2:])
    rows = len(show) * (1 + len(labels))
    fig, axes = plt.subplots(rows, T, figsize=(1.25 * T + 1.6, 1.3 * rows + 0.5), squeeze=False, constrained_layout=True)
    for r, b in enumerate(show):
        base = r * (1 + len(labels))
        for t in range(T):
            axes[base, t].imshow(framed(frames[b, t], GREY, 2))
            if r == 0:
                axes[base, t].set_title(f"context {t + 1}" if t < context else f"+{(t - context + 1) * frameskip}", fontsize=8)
            for c, name in enumerate(labels):
                ax = axes[base + 1 + c, t]
                if t < context:
                    ax.imshow(np.full_like(frames[b, t], 255))
                else:
                    k = t - context
                    ax.imshow(framed(flat[results[name]["nn"][b, k]], GREEN if results[name]["hit"][b, k] else RED, 9))
        axes[base, 0].set_ylabel("Real", fontsize=9, fontweight="bold")
        for c, name in enumerate(labels):  # the context cells of a model row are empty: write its name there
            axes[base + 1 + c, 0].text(0.05, 0.5, f"{name}\nimagines:", transform=axes[base + 1 + c, 0].transAxes,
                                       ha="left", va="center", fontsize=10, clip_on=False, zorder=5)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Real future (top of each block) and each model's imagined future, shown as the nearest real frame. "
                 "Columns: environment steps ahead. Green = the retrieved frame is as close to the truth as its neighbour in time.", fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def make_error_plot(out, labels, results, frameskip, env):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for i, name in enumerate(labels):
        r = results[name]
        x = (np.arange(len(r["err"])) + 1) * frameskip
        a1.plot(x, r["err"], "o-", color=f"C{i}", label=name)
        a1.plot(x, r["still"], "--", color=f"C{i}", alpha=0.6)
        a2.plot(x, 100 * np.asarray(r["near"]), "o-", color=f"C{i}", label=name)
    a1.plot([], [], "--", color="0.4", label='"nothing changes" baseline')
    a1.set_xlabel("environment steps imagined ahead"); a1.set_ylabel("latent error / latent variance"); a1.set_yscale("log")
    a1.set_title("Prediction error of the imagined latent"); a1.legend(fontsize=8)
    a2.set_xlabel("environment steps imagined ahead"); a2.set_ylabel("% retrieving the right frame"); a2.set_ylim(-3, 103)
    a2.set_title("Does the imagined latent land on the right frame?"); a2.legend(fontsize=8)
    fig.suptitle(f"Open-loop imagination on {env}", fontsize=11)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env", default="cube", choices=list(DATA_CFG))
    ap.add_argument("--runs", nargs="+", required=True, help="Label=run[:checkpoint]")
    ap.add_argument("--h5", default=None, help="dataset file (default: the environment's file under $STABLEWM_HOME/datasets)")
    ap.add_argument("--horizon", type=int, default=8, help="imagined steps (each is `frameskip` environment steps)")
    ap.add_argument("--context", type=int, default=3, help="real frames shown first (3 = as in training, 1 = as the planner)")
    ap.add_argument("--windows", type=int, default=96, help="windows encoded; all their frames form the retrieval bank")
    ap.add_argument("--show", type=int, default=3, help="windows drawn in the video and filmstrip")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=3)
    ap.add_argument("--out", default=str(HERE / "imagined_rollout"))
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pixels, action, frameskip, history = load_windows(a.env, a.h5, a.windows, a.context + a.horizon, a.seed)
    frames = to_uint8(pixels)  # [B, T, H, W, 3]
    motion = np.abs(frames[:, a.context:].astype(np.int16) - frames[:, a.context - 1:a.context].astype(np.int16)).mean((1, 2, 3, 4))
    show = list(np.argsort(-motion)[:a.show])  # most visible motion; independent of any model

    results, labels, metrics = {}, [], []
    for spec in a.runs:
        m = re.fullmatch(r"(?P<label>[^=]+)=(?P<run>[^:]+)(?::(?P<ckpt>.+))?", spec)
        assert m, f"bad spec {spec!r}: expected Label=run[:checkpoint]"
        ckpt = find_checkpoint(m["run"], m["ckpt"])
        if ckpt is None:
            print(f"SKIP {spec}: no checkpoint under $STABLEWM_HOME/checkpoints/{m['run']}", flush=True)
            continue
        model = swm.wm.utils.load_pretrained(ckpt).to(device).eval().requires_grad_(False)
        emb, pred = rollout(model, pixels, action, a.context, a.horizon, history, device)
        r = analyse(emb, pred, a.context, frames)
        results[m["label"]] = r
        labels.append(m["label"])
        metrics.append(dict(label=m["label"], checkpoint=ckpt, **{k: r[k] for k in ("err", "still", "exact", "near")}))
        print(f"{m['label'][:28]:28s} {ckpt:44s} error at step 1 / last: {r['err'][0]:.3f} / {r['err'][-1]:.3f} "
              f"(nothing-changes: {r['still'][0]:.3f} / {r['still'][-1]:.3f})   retrieves the right frame: "
              f"{100 * r['near'][0]:.0f}% / {100 * r['near'][-1]:.0f}%", flush=True)
        del model
    assert labels, "no checkpoint found for any run"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    make_video(out / f"rollout_{a.env}", frames, labels, results, show, a.context, a.horizon, frameskip, a.fps)
    make_filmstrip(out / f"rollout_{a.env}_filmstrip.png", frames, labels, results, show, a.context, a.horizon, frameskip)
    make_error_plot(out / f"rollout_{a.env}_error.png", labels, results, frameskip, a.env)
    json.dump(dict(env=a.env, context=a.context, horizon=a.horizon, frameskip=frameskip, windows=len(pixels),
                   bank_frames=int(frames.shape[0] * frames.shape[1]), runs=metrics), open(out / f"rollout_{a.env}_metrics.json", "w"), indent=1)
    print(f"wrote {out}/rollout_{a.env}.mp4 / .gif, _filmstrip.png, _error.png, _metrics.json")


if __name__ == "__main__":
    main()
