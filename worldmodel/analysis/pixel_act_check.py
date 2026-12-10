"""Can the pixel_act score pull the arm into a latent that holds only the rectangles? Reacher frames, clean and with
the sliding rectangles (CPU or GPU, minutes; torch + h5py; $STABLEWM_HOME/datasets/reacher.h5 by default).

  python worldmodel/analysis/pixel_act_check.py --out pixact.json

pixel_act (train.py, Epi-pix) scores the action-centred features of (z_t, a_t) against R(x_{t+1}) - R(x_t), the
training reservoir's view of the frame change (same CNN, width 192, seed 4000). Here z_t is replaced by parts of
the TRUE state, so the numbers say what the score would pay for, and pull toward, if the latent held them:

  levels   the held-out score (mean +- s.e. over disjoint batches of 384 rows, the training size) with the observer
           given  rects       the rectangles' state only: what latent_act's collapsed latent holds; the score it
                              still gets is the action's pose-averaged effect on the frame (l0 in train.py)
                  rects+pose  plus the arm's joint angles (sin, cos): what encoding the arm earns on top
                  rects+pose+vel  plus the joint velocities
  pull     at the collapsed state (rects only), the gradient of the score toward an empty latent slot that would carry
           the arm's pose, against the same slot fed a matched control (another row's pose: same statistics, no
           information about this row). The batch-to-batch noise of the held-out score is large and averages out
           over training steps; what accumulates is the systematic part, estimated without the noise's bias as
           |E g|^2 = mean over pairs of batches i != j of <g_i, g_j>. `steps` ~ |g|^2 / |E g|^2 is roughly how many
           steps the systematic part needs to outgrow the noise. The same is reported for latent_act's own target
           (the change of that latent), whose pull at this state should be ~0: it shrinks with what the latent leaves out.

On the smoke-test stand-in (smoke_test.py) pixel_act's pull was |E g|^2 = 0.066 +- 0.020 against a control at
~0, about 2% of one batch's gradient, and latent_act's was 0 within noise. Real frames decide the size.
Batches are split by episode (first half of each batch from one set of episodes, second from another), as the
training windows split their halves, so the two cross-fitted readouts never share frames.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the compression filters of the dataset's pixels)
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # worldmodel/
sys.path.insert(0, str(HERE.parent.parent))   # repo root (epiplexity.py)
from distractor import EdgeRects  # noqa: E402
from epiplexity import LatentReservoir, Reservoir, action_centred, heldout_score  # noqa: E402

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
HALF = 192  # rows per half-batch: 384 per batch, as train.py (128 windows x 3 pairs)


def rect_state(rects, episode, steps, size=224):
    """The rectangles' state per frame: per rectangle edge one-hot, width, position on its edge (sin, cos), colour."""
    out = []
    for edge, width, start, vel, r, g, b in rects.rects(episode, size):
        ang = 2 * math.pi * ((start + vel * steps / rects.stride) % size) / size
        fixed = np.r_[np.eye(4)[int(edge)], width / 36, r / 255, g / 255, b / 255]
        out.append(np.c_[np.broadcast_to(fixed, (len(steps), 8)), np.sin(ang), np.cos(ang)])
    return np.concatenate(out, 1)


@torch.no_grad()
def cnn_features(res, frames, dev, bs=64):
    """uint8 [n, H, W, 3] -> the reservoir's features [n, W], ImageNet-normalised input as in training."""
    out = []
    for i in range(0, len(frames), bs):
        x = torch.as_tensor(frames[i:i + bs]).permute(0, 3, 1, 2).float().div(255)
        x = ((x - IMNET_MEAN) / IMNET_STD).to(dev)
        out.append(res(x).float().cpu())
    return torch.cat(out)


def collect(args, dev):
    """Pairs (frame k, frame k + frameskip) within episodes, with their action block, state parts and the reservoir's
    view of the frame change, clean and with the rectangles."""
    fs = args.frameskip
    with h5py.File(args.h5, "r") as f:
        ep, step = f["ep_idx"][:], f["step_idx"][:]
        act = f["action"][:].astype(np.float64).reshape(len(ep), -1)
        qpos = f["qpos"][:].astype(np.float64).reshape(len(ep), -1)[:, :2]
        qvel = f["qvel"][:].astype(np.float64).reshape(len(ep), -1)[:, :2]
        a_mu, a_sd = np.nanmean(act, 0), np.nanstd(act, 0)
        act = (act - a_mu) / np.where(a_sd > 0, a_sd, 1)
        bad = np.isnan(act).any(1)
        starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
        ends = np.r_[starts[1:], len(ep)]
        assert len(np.unique(ep[starts])) == len(starts), "episodes must be contiguous in the file"
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(starts))
        res = Reservoir(192, 4000).to(dev).eval()
        rects = EdgeRects("rect2", seed=args.rect_seed, env="reacher")
        P = {k: [] for k in ("a", "y_clean", "y_rect", "rects", "pose", "vel", "rects_next", "pose_next", "half")}
        n, t0 = 0, time.time()
        for j, e in enumerate(order):
            s, t = starts[e] + int(rng.integers(fs)), ends[e]
            idx = np.arange(s, t, fs)                       # the frames a training window at this phase would see
            if len(idx) < 2:
                continue
            frames = f["pixels"][s:t:fs]
            assert len(frames) == len(idx)
            epi = int(ep[idx[0]])
            r_clean = cnn_features(res, frames, dev)
            r_rect = cnn_features(res, rects(frames, epi, step[idx]), dev)
            k = np.arange(len(idx) - 1)
            ok = np.array([not bad[i:i + fs].any() for i in idx[k]])
            k = k[ok]
            P["a"].append(np.stack([act[i:i + fs].reshape(-1) for i in idx[k]]))
            P["y_clean"].append((r_clean[k + 1] - r_clean[k]).numpy())
            P["y_rect"].append((r_rect[k + 1] - r_rect[k]).numpy())
            P["rects"].append(rect_state(rects, epi, step[idx[k]]))
            P["pose"].append(np.c_[np.sin(qpos[idx[k]]), np.cos(qpos[idx[k]])])
            P["vel"].append(qvel[idx[k]])
            P["rects_next"].append(rect_state(rects, epi, step[idx[k + 1]]))
            P["pose_next"].append(np.c_[np.sin(qpos[idx[k + 1]]), np.cos(qpos[idx[k + 1]])])
            P["half"].append(np.full(len(k), j % 2))
            n += len(k)
            if j % 20 == 0:
                print(f"  {n} pairs from {j + 1} episodes, {time.time() - t0:.0f}s", flush=True)
            if n >= args.pairs:
                break
    P = {k: np.concatenate(v) for k, v in P.items()}
    for k in ("rects", "pose", "vel"):  # the latent is BatchNorm'd: unit variance per dimension (next frame: same map)
        mu, sd = P[k].mean(0), P[k].std(0)
        sd = np.where(sd > 0, sd, 1)
        for kk in (k, k + "_next"):
            if kk in P:
                P[kk] = (P[kk] - mu) / sd
    return {k: torch.as_tensor(v) for k, v in P.items()}


def batches(P, seed):
    """Disjoint batches of 2 x HALF rows: first half from one episode set, second from the other."""
    g = np.random.default_rng(seed)
    a, b = [g.permutation(np.flatnonzero(P["half"].numpy() == h)) for h in (0, 1)]
    m = min(len(a), len(b)) // HALF
    return [np.r_[a[i * HALF:(i + 1) * HALF], b[i * HALF:(i + 1) * HALF]] for i in range(m)]


def levels(P, bl, target):
    lat = {}
    out = {}
    for name, parts in (("rects", ["rects"]), ("rects+pose", ["rects", "pose"]), ("rects+pose+vel", ["rects", "pose", "vel"])):
        s = torch.cat([P[p] for p in parts], 1).float()
        lat.setdefault(s.shape[1], LatentReservoir(s.shape[1], P["a"].shape[1], 192, 4000))
        v = torch.tensor([float(heldout_score(P[target][i].float(), action_centred(lat[s.shape[1]], s[i], P["a"][i].float())))
                          for i in bl])
        out[name] = (float(v.mean()), float(v.std() / len(v) ** 0.5))
    return out


def pull(P, bl, target, slot=16, seed=0):
    """Gradient of the score at the collapsed state (rects only) toward a slot fed the pose vs a matched control."""
    g = torch.Generator().manual_seed(seed)
    lat = LatentReservoir(P["rects"].shape[1] + slot, P["a"].shape[1], 192, 4000)
    ga, gc = [], []
    for i in bl:
        pose = P["pose"][i].float()
        # control: another row's pose from the same half (keeps the halves independent), so same statistics
        perm = torch.cat([torch.randperm(HALF, generator=g), HALF + torch.randperm(HALF, generator=g)])
        Pa = torch.zeros(pose.shape[1], slot, requires_grad=True)
        Pc = torch.zeros(pose.shape[1], slot, requires_grad=True)
        z = torch.cat([P["rects"][i].float(), pose @ Pa + pose[perm] @ Pc], 1)
        if target == "latent_act":  # its own target: the change of this latent, which the slot only enters through
            zs = torch.cat([P["rects_next"][i].float(), P["pose_next"][i].float() @ Pa + P["pose_next"][i][perm].float() @ Pc], 1)
            y = zs - z
        else:
            y = P[target][i].float()
        s = heldout_score(y, action_centred(lat, z, P["a"][i].float()))
        a_, c_ = torch.autograd.grad(s, (Pa, Pc))
        ga.append(a_.flatten()); gc.append(c_.flatten())

    def stats(G):
        G = torch.stack(G).double()
        n = len(G)
        dots = (G @ G.T).fill_diagonal_(0)
        sig = float(dots.sum() / (n * (n - 1)))
        se = float(dots.sum(1).div(n - 1).std() / n ** 0.5)
        return sig, se, float(G.pow(2).sum(1).mean())

    (sa, ea, na), (sc, ec, _) = stats(ga), stats(gc)
    return dict(arm=sa, arm_se=ea, control=sc, control_se=ec, one_batch=na,
                steps=(na / sa) if sa > 2 * ea else float("inf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", default=os.path.join(os.environ.get("STABLEWM_HOME", "."), "datasets", "reacher.h5"))
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--pairs", type=int, default=24576, help="pairs collected (batches of 384: 64 at the default)")
    ap.add_argument("--rect-seed", type=int, default=3072, help="seed of the sliding rectangles (the runs' training seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="also write the numbers to this json file")
    args = ap.parse_args()
    # the CPUs this process may use (a Slurm allocation, not the whole node's os.cpu_count())
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    print(f"{args.h5}: collecting {args.pairs} pairs on {dev}", flush=True)
    P = collect(args, dev)
    bl = batches(P, args.seed)
    print(f"{len(P['a'])} pairs, {len(bl)} disjoint batches of {2 * HALF} rows, {time.time() - t0:.0f}s\n", flush=True)
    res = {}
    for cond, target in (("clean", "y_clean"), ("rect2", "y_rect")):
        lv = levels(P, bl, target)
        pl = pull(P, bl, target, seed=args.seed)
        res[cond] = dict(levels=lv, pull_pixel_act=pl)
        print(f"{cond}: held-out pixel_act score (mean +- s.e. over batches) with the observer given")
        for k, (m, e) in lv.items():
            print(f"  {k:16s} {m:8.2f} +- {e:.2f}")
        print(f"  pull toward the pose at the collapsed state: |E g|^2 arm {pl['arm']:+.4g} +- {pl['arm_se']:.2g}, "
              f"control {pl['control']:+.4g} +- {pl['control_se']:.2g}, one batch |g|^2 {pl['one_batch']:.3g}"
              f" -> ~{pl['steps']:.0f} steps to outgrow the noise\n", flush=True)
    la = pull(P, bl, "latent_act", seed=args.seed)
    res["latent_act_pull"] = la
    print(f"latent_act's own target, same state and slot: |E g|^2 arm {la['arm']:+.4g} +- {la['arm_se']:.2g}, "
          f"control {la['control']:+.4g} +- {la['control_se']:.2g} (expected ~0 for both)")
    print(f"\ndone in {time.time() - t0:.0f}s")
    if args.out:
        json.dump(dict(args=vars(args), n_pairs=len(P["a"]), n_batches=len(bl), **res), open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
