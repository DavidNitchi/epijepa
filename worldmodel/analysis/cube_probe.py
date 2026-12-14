"""What a Cube latent holds and how the planner's cost and its success depend on it (OGBench cube_single).

Cube's success counts the CUBE only: it must end within 4 cm of where it is in the goal frame. The planner,
though, minimises the latent distance to the whole goal frame, arm included. A latent that is mostly arm can then
plan the arm to the goal pose and leave the cube where it is, and the headline success hides this: with the goal
25 steps ahead, about half the starts already have the cube in place, so a random policy scores ~45%. For every
checkpoint (encoded exactly as the planner sees frames: eval-mode model, ImageNet-normalised 224-px frame):

  Probes          ridge read-out of each part of the true state from z, fitted on frames of half of the episodes
                  and judged on the other half (an episode fixes the cube's start, so shared episodes would let a
                  read-out recall the cube from the arm). R^2 per part: cube position, cube yaw (sin, cos of 4x the
                  yaw: the cube's 90-degree symmetry), effector position, gripper opening, arm joints (sin, cos).
                  `--mlp-probe` adds a 2-layer MLP. The row `(pixels 32x32)` is the same read-out from the
                  downsampled frame, for reference.
  Goal distance   for K goal frames against all frames: rank correlation of the latent squared distance to the
                  goal (the planner's cost) with the cube's distance to its goal position, with the effector's,
                  and the PARTIAL correlations: cube given the arm (effector + gripper) and arm given the cube.
                  The arm and the cube move together in expert data, so only the partial ones say what the cost
                  responds to. `ρ cube|arm ~ 0` = the cost ignores the cube once the arm is matched.
                  Along trajectories: inside each eval-like window (start, +5, ..., +25 = the goal), the rank
                  correlation of the cost with steps-to-goal, for windows where the cube stays (≤ 4 cm, the
                  success radius) and where it moves; and with the cube's distance to its goal, where it moves.
  Variance        the share of the latent's variance (pooled over its dimensions, i.e. in the planner's own
                  Euclidean metric) that the true state explains: state -> z, held-out R^2, linear and MLP,
                  for nested state sets: cube | arm | cube + arm | cube + arm + velocities. The increments are
                  the unique shares. The encoder sees ONE frame, so velocities are not in its input: what they add
                  is motion the latent infers from pose (the expert's motion correlates with it). The goal marker
                  is not rendered, so it is not part of the state.
  Success split   the planning evaluations already logged for each run (eval.py; no planning here), split by what
                  the goal asks for: `cube in place` (the cube moves ≤ 4 cm between start and goal: success is
                  decided by the first step, so ~100% for any policy that does not knock it away), `cube moves`,
                  and bins of how far (4-10, 10-20, > 20 cm). Wilson 95% intervals. The starts are rebuilt from the
                  dataset with eval.py's sampler (eval_starts.py) and lined up with the logged episode_successes,
                  or read from <results>.starts.jsonl (written by eval.py from now on). The random policy's log
                  ($STABLEWM_HOME/random/ogb_cube_results.txt) is the floor.

  python analysis/cube_probe.py --runs "SIGReg=cube_sigreg_s3072" "Latent=cube_latent_s3072_w0.1:weights_step60000.pt"
A spec is  Label=run[:checkpoint file], the run a folder under $STABLEWM_HOME/checkpoints (latest weights_step*.pt
by default). Runs on CPU in a few minutes per model (3000 frames).

Output (--out): cube_probe_metrics.json, cube_probe_{probe,dist,variance,success}.png, cube_probe_data.npz.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (compression filters of the dataset)
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # worldmodel/: eval_starts, module.ProjectorBN (named in checkpoint configs)
sys.path.insert(0, str(HERE))
from eval_starts import chunk as chunk_rows, displacement, sample_starts, valid_starts  # noqa: E402
from latent_map import (encode, find_checkpoint, mlp_r2, parse, pixel_features, plt_, pooled_r2, readout,  # noqa: E402
                        spearman, split_order)

GOAL_OFFSET = 25            # eval.goal_offset_steps (config/eval/cube.yaml)
STRIDE = 5                  # the planner's frameskip: frames of a window are start, +5, ..., +25
RADIUS = 0.04               # the simulator's success radius (cube_env._compute_successes)
BINS = (0.04, 0.10, 0.20)   # metres: cube displacement bins of the "cube moves" split
FINE = (1, 2, 3)            # env-step lags below one planner step, from extra frames after each window's start
LAGS = FINE + tuple(range(STRIDE, GOAL_OFFSET + 1, STRIDE))   # the lag curve: 1, 2, 3, 5, 10, ..., 25 env steps
CUBE, YAW, EFF, GRIP = "privileged_block_0_pos", "privileged_block_0_yaw", "proprio_effector_pos", "proprio_gripper_opening"


# --------------------------------------------------------------------------------------------------------- data
def yaw_from_quat(q):
    """Yaw of (w, x, y, z) quaternions."""
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def layout(ds):
    """A dataset's on-disk layout, for the log: chunk shape and compression filter."""
    return f"chunks={ds.chunks}, compression={ds.compression or (list(ds._filters) or ['none'])[0]}"


def load(h5, n_windows, seed, lag_windows):
    """Eval-like windows (start, +5, ..., +25 within one episode, starts from eval.py's valid set) and their frames.

    Returns cols (full ep / step / cube / effector columns, for rebuilding eval start sets), and d: the frames'
    pixels, episode, state parts, velocities, and win [M, 6] (frame index of every window's frames; the last is
    its goal). d["fine"] holds the extra frames at start + 1, 2, 3 of `lag_windows` of the windows (a seeded subset).

    Reads are shaped for a large compressed file on a shared file system: the small state columns are read whole,
    once, and indexed in memory, and the pixels one frame at a time through a chunk cache, window by window, so each
    compressed chunk is decompressed once. A list or strided selection (f["pixels"][rows]) is ~20x slower on
    chunks of many compressed frames: measured 30 ms for a window's 6 frames against 1.3 ms frame by frame."""
    t0 = time.time()
    # a chunk cache that holds a few decompressed chunks (the released files pack 100 frames, ~15 MB, per chunk; HDF5's
    # default cache is 1 MB): the starts are sorted, so windows that share a chunk are read one after the other
    with h5py.File(h5, "r", rdcc_nbytes=256 * 1024 ** 2, rdcc_nslots=100003) as f:
        print("columns: " + ", ".join(f"{k}{tuple(f[k].shape[1:])}" for k in sorted(f.keys()) if isinstance(f[k], h5py.Dataset)), flush=True)
        print(f"pixels: {layout(f['pixels'])}", flush=True)
        ep_key = next(c for c in ("ep_idx", "episode_idx") if c in f)
        n = len(f[ep_key])

        def full(key):
            t = time.time()
            v = f[key][:].reshape(n, -1)
            print(f"  read {key} {v.shape} ({layout(f[key])}) in {time.time() - t:.1f}s", flush=True)
            return v

        cols = dict(ep=full(ep_key).reshape(-1), step=full("step_idx").reshape(-1).astype(np.int64),
                    cube=full(CUBE)[:, :3].astype(np.float64), eff=full(EFF)[:, :3].astype(np.float64))
        ep, step = cols["ep"], cols["step"]
        starts = np.sort(np.random.default_rng(seed).choice(np.nonzero(valid_starts(ep, step, GOAL_OFFSET))[0], n_windows, replace=False))
        offs = np.arange(0, GOAL_OFFSET + 1, STRIDE)
        win = starts[:, None] + offs
        assert (ep[win] == ep[starts][:, None]).all() and (step[win] == step[starts][:, None] + offs).all(), \
            "rows of an episode are not consecutive steps"
        rows, inv = np.unique(win, return_inverse=True)
        # extra frames at start + 1, 2, 3 env steps of a subset of the windows: the short lags of the distance-versus-
        # lag curve (kept apart, so every other metric sees the same frames whatever the subset)
        lagw = np.arange(len(starts)) if lag_windows >= len(starts) else \
            np.sort(np.random.default_rng([seed, 23]).choice(len(starts), lag_windows, replace=False))
        fine = starts[lagw][:, None] + np.asarray(FINE)
        frows, finv = np.unique(fine, return_inverse=True)
        # velocities by finite differences: from the previous row, or to the next one on an episode's first row
        nb = np.where(step[rows] > 0, rows - 1, rows + 1)
        sgn = np.where(step[rows] > 0, 1.0, -1.0)[:, None]

        if YAW in f:
            yaw = full(YAW)[:, 0].astype(np.float64)
        else:
            print(f"NOTE: no {YAW}; the cube's yaw comes from privileged_block_0_quat (w, x, y, z)")
            yaw = yaw_from_quat(full("privileged_block_0_quat")[:, :4].astype(np.float64))
        qpos = full("qpos") if "qpos" in f else None
        if "proprio_joint_pos" in f:
            joints = full("proprio_joint_pos").astype(np.float64)
        else:
            print("NOTE: no proprio_joint_pos; the arm joints are qpos[:, :6] (UR5e first in OGBench's qpos)")
            joints = qpos[:, :6].astype(np.float64)
        if qpos is not None:  # the cube's free joint should be the last 7 entries of qpos: a check of that layout
            gap = np.abs(qpos[rows, -7:-4] - cols["cube"][rows]).max()
            print(f"qpos layout check: max |qpos[-7:-4] - {CUBE}| = {gap:.2e}" + ("" if gap < 1e-4 else "  (not the cube's free joint)"))
            del qpos
        parts = dict(cube=cols["cube"], yaw4=np.c_[np.sin(4 * yaw), np.cos(4 * yaw)], eff=cols["eff"],
                     grip=full(GRIP)[:, :1].astype(np.float64), joints=np.c_[np.sin(joints), np.cos(joints)])
        del yaw, joints
        vel = {k: sgn * (v[rows] - v[nb]) for k, v in parts.items()}

        # pixels: one read per window (its frames and, if it has them, its extra frames), placed by row
        t = time.time()
        px = f["pixels"]
        pixels = np.empty((len(rows), *px.shape[1:]), px.dtype)
        fpix = np.empty((len(frows), *px.shape[1:]), px.dtype)
        sub = np.full(len(starts), -1)
        sub[lagw] = np.arange(len(lagw))
        for i, s in enumerate(starts):
            mine = s + offs
            extra = fine[sub[i]] if sub[i] >= 0 else np.empty(0, np.int64)
            idx = np.unique(np.concatenate([mine, extra]))
            block = np.stack([px[j] for j in idx])  # single-frame reads: with the chunk cache each chunk is
            # decompressed once, where a list or strided selection on a compressed multi-frame chunk costs ~20x more
            pixels[np.searchsorted(rows, mine)] = block[np.searchsorted(idx, mine)]
            if len(extra):
                fpix[np.searchsorted(frows, extra)] = block[np.searchsorted(idx, extra)]
        print(f"  read {len(rows) + len(frows)} frames ({len(starts)} windows) in {time.time() - t:.1f}s", flush=True)
        d = dict(pixels=pixels, ep=ep[rows], win=inv.reshape(win.shape), starts=starts,
                 **{k: v[rows] for k, v in parts.items()}, vel=np.concatenate([vel[k] for k in parts], 1))
        d["fine"] = dict(pixels=fpix, idx=finv.reshape(fine.shape), win=lagw, **{k: v[frows] for k, v in parts.items()})
    d["trivial"] = np.linalg.norm(d["cube"][d["win"][:, -1]] - d["cube"][d["win"][:, 0]], axis=1) <= RADIUS
    print(f"loaded {len(rows)} window frames + {len(frows)} lag frames in {time.time() - t0:.1f}s", flush=True)
    return cols, d


# ------------------------------------------------------------------------------------------------------ metrics
PROBES = {"cube position": ["cube"], "cube yaw": ["yaw4"], "effector": ["eff"], "gripper": ["grip"], "arm joints": ["joints"]}
SETS = {"cube": ["cube", "yaw4"], "arm": ["eff", "grip", "joints"], "cube+arm": ["cube", "yaw4", "eff", "grip", "joints"]}


def target(d, keys):
    return torch.from_numpy(np.concatenate([d[k] for k in keys], 1)).double()


def probes(z, d, order, mlp):
    """Held-out R^2 (mean over the part's columns) of each state part read out of z; the read-outs of the cube's
    and the effector's position for the figure."""
    out, pred = {}, {}
    for name, keys in PROBES.items():
        raw = target(d, keys)[order]
        mu, sd = raw.mean(0), raw.std(0).clamp_min(1e-12)
        y = (raw - mu) / sd  # the MLP's pooled R^2 is then the mean over columns
        p, r2 = readout(z[order], y)
        out[name] = float(r2.mean())
        if mlp:
            out[name + " (MLP)"] = mlp_r2(z[order], y)
        if keys[0] in ("cube", "eff"):
            pred[keys[0]] = (p * sd + mu).numpy()  # back in metres, for the held-out (odd) rows
    out["cube"] = float(np.mean([out["cube position"]] * 3 + [out["cube yaw"]] * 2))   # mean over the 5 cube columns
    out["arm"] = float(np.mean([out["effector"]] * 3 + [out["gripper"]]))               # effector xyz + gripper
    return out, pred


def variance(z, d, order):
    """Share of the latent's variance explained by nested state sets (held-out pooled R^2, linear and MLP)."""
    out = {}
    sets = dict(SETS, **{"cube+arm+vel": None})
    for name, keys in sets.items():
        x = torch.cat([target(d, SETS["cube+arm"]), torch.from_numpy(d["vel"]).double()], 1) if keys is None else target(d, keys)
        xo, zo = x[order], z[order]
        p, _ = readout(xo, zo, score=pooled_r2)
        out[name] = pooled_r2(zo[1::2], p)
        out[name + " (MLP)"] = mlp_r2(xo, zo)
    pos = lambda k: max(out[k], 0.0)  # a held-out R^2 below 0 explains nothing
    for sfx in ("", " (MLP)"):
        out["cube unique" + sfx] = pos("cube+arm" + sfx) - pos("arm" + sfx)
        out["arm unique" + sfx] = pos("cube+arm" + sfx) - pos("cube" + sfx)
        out["velocity adds" + sfx] = pos("cube+arm+vel" + sfx) - pos("cube+arm" + sfx)
    return out


def rank(x):
    return x.argsort().argsort().double()


def partial_spearman(a, b, controls):
    """Rank correlation of a and b after removing from both ranks what is linear in the controls' ranks."""
    c = torch.stack([torch.ones(len(a), dtype=torch.float64)] + [rank(v) for v in controls], 1)
    res = lambda r: r - c @ torch.linalg.lstsq(c, r[:, None]).solution[:, 0]
    return float(torch.corrcoef(torch.stack([res(rank(a)), res(rank(b))]))[0, 1])


def mean_se(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    return (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 1 else (float("nan"), float("nan"))


def goal_distance(z, d, goals, keep_pts):
    """Per goal frame, over all other frames: the cost against the cube's and the arm's distance (see top)."""
    cube, eff, grip = (torch.from_numpy(d[k]).double() for k in ("cube", "eff", "grip"))
    acc = {k: [] for k in ("rho_cube", "rho_eff", "rho_cube|arm", "rho_arm|cube")}
    pts = []
    for i, g in enumerate(goals):
        m = torch.arange(len(z)) != g
        dz = ((z[m] - z[g]) ** 2).sum(1)
        dc, de, dg = (cube[m] - cube[g]).norm(dim=1), (eff[m] - eff[g]).norm(dim=1), (grip[m] - grip[g]).abs()[:, 0]
        acc["rho_cube"].append(spearman(dz, dc))
        acc["rho_eff"].append(spearman(dz, de))
        acc["rho_cube|arm"].append(partial_spearman(dz, dc, [de, dg]))
        acc["rho_arm|cube"].append(partial_spearman(dz, de, [dc]))
        if i < keep_pts:
            pts.append(np.stack([dc.numpy(), de.numpy(), (dz / dz.median()).numpy()], 1))
    out = {}
    for k, v in acc.items():
        out[k], out[k + " se"] = mean_se(v)
    return out, np.concatenate(pts)


def along_windows(z, d):
    """Inside each window: the cost of start, +5, ..., +20 to the goal (+25), against steps-to-goal and against the
    cube's distance to its goal position."""
    w, triv = d["win"], d["trivial"]
    cube = torch.from_numpy(d["cube"]).double()
    steps = torch.arange(GOAL_OFFSET, 0, -STRIDE).double()
    r_steps, r_cube = [], []
    for row in w:
        dz = ((z[row[:-1]] - z[row[-1]]) ** 2).sum(1)
        r_steps.append(spearman(dz, steps))
        dc = (cube[row[:-1]] - cube[row[-1]]).norm(dim=1)
        r_cube.append(spearman(dz, dc) if float(dc.std()) > 1e-6 else float("nan"))
    r_steps, r_cube = np.asarray(r_steps), np.asarray(r_cube)
    out = {}
    for name, v in (("rho_steps cube in place", r_steps[triv]), ("rho_steps cube moves", r_steps[~triv]),
                    ("rho_cubedist cube moves", r_cube[~triv])):
        out[name], out[name + " se"] = mean_se(v)
    return out


def lag_curve(r, rf, d):
    """Distance versus lag: the mean squared distance between frames k env steps apart in the same window, divided
    by the mean squared distance between two random frames (2 x the total variance), for k in LAGS.

    0 = frames k steps apart are identical, 1 = they are as far apart as unrelated frames: 1 - D(k) is the
    variance-weighted lag-k autocorrelation of the representation. Two versions: `D` on r as is (the planner's
    Euclidean metric, dominated by high-variance directions) and `std D` with every coordinate scaled to unit
    variance (each direction counts the same, as for a per-coordinate normalised score). `D5/D25` is the share of the
    25-step distance already covered after one planner step: for a smooth code on a straight path ~ (5/25)^2 = 0.04,
    for a random walk ~ 0.2, for a code that has saturated within one step ~ 1."""
    w, fi, fw = d["win"], d["fine"]["idx"], d["fine"]["win"]
    out = {}
    for tag, scale in (("", False), ("std ", True)):
        a, b = r, rf
        if scale:
            mu, sd = r.mean(0), r.std(0).clamp_min(1e-8)
            a, b = (r - mu) / sd, (rf - mu) / sd
        rand = 2 * float(((a - a.mean(0)) ** 2).sum(1).mean())
        for j, k in enumerate(FINE):
            out[f"{tag}D{k}"] = float(((b[fi[:, j]] - a[w[fw, 0]]) ** 2).sum(1).mean()) / rand
        for m in range(1, w.shape[1]):  # every pair of window frames m planner steps apart
            i0, i1 = w[:, :-m].reshape(-1), w[:, m:].reshape(-1)
            out[f"{tag}D{m * STRIDE}"] = float(((a[i1] - a[i0]) ** 2).sum(1).mean()) / rand
        out[f"{tag}D5/D25"] = out[f"{tag}D{STRIDE}"] / out[f"{tag}D{GOAL_OFFSET}"]
    return out


def state_matrix(src):
    return torch.from_numpy(np.concatenate([src[k] for k in SETS["cube+arm"]], 1)).double()


def spectrum(z):
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    return dict(var_pc12=float((s[:2] ** 2).sum() / (s ** 2).sum()), erank=float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())))


# ------------------------------------------------------------------------------------------------ success split
def wilson(k, n, zq=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + zq * zq / (2 * n)) / (1 + zq * zq / n)
    h = zq * np.sqrt(p * (1 - p) / n + zq * zq / (4 * n * n)) / (1 + zq * zq / n)
    return float(c - h), float(c + h)


def parse_log(path):
    """The calls in an eval.py results file: config fields and the logged episode successes, in file order."""
    calls = []
    for block in Path(path).read_text().split("==== CONFIG ====")[1:]:
        if "==== RESULTS ====" not in block:
            continue
        cfg_text, res = block.split("==== RESULTS ====", 1)
        cfg = yaml.safe_load(cfg_text) or {}
        ev = cfg.get("eval", {}) or {}
        m = re.search(r"'episode_successes':\s*array\(\[(.*?)\]", res, re.S)
        rate = re.search(r"'success_rate':\s*([0-9.eE+-]+)", res)
        if not m or "..." in m.group(1):
            print(f"NOTE: {path}: a call without a readable episode_successes array; skipped")
            continue
        succ = np.array([t == "True" or (t != "False" and float(t) > 0.5) for t in re.findall(r"True|False|[0-9.]+", m.group(1))])
        preds = ev.get("goal_predicates") or [{"key": CUBE, "tol": RADIUS}]
        calls.append(dict(policy=str(cfg.get("policy")), seed=int(cfg.get("seed", 42)), num_eval=int(ev.get("num_eval", 50)),
                          nontrivial=bool(ev.get("nontrivial", False)), eval_chunk=str(cfg.get("eval_chunk") or ""),
                          distractor=str(cfg.get("distractor") or ""), goal_offset=int(ev.get("goal_offset_steps", GOAL_OFFSET)),
                          predicates=preds, success=succ, logged_rate=float(rate.group(1)) if rate else float("nan")))
    return calls


def rebuild_rows(call, cols, h5, cache):
    """The start rows of a logged call, with eval.py's sampler (eval_starts.sample_starts) on the dataset columns."""
    key = (call["num_eval"], call["seed"], call["goal_offset"], call["nontrivial"], json.dumps(call["predicates"], sort_keys=True))
    if key not in cache:
        preds = None
        if call["nontrivial"]:
            preds = []
            for p in call["predicates"]:
                if p["key"] not in cols:
                    with h5py.File(h5, "r") as f:
                        cols[p["key"]] = f[p["key"]][:]
                preds.append((cols[p["key"]], p["tol"]))
        cache[key] = sample_starts(cols["ep"], cols["step"], call["num_eval"], call["seed"], call["goal_offset"], preds)
    rows = cache[key]
    if call["eval_chunk"]:
        i, n = (int(x) for x in call["eval_chunk"].split("/"))
        rows = chunk_rows(rows, i, n)
    return rows


def read_jsonl(path):
    """Calls from eval.py's <results>.starts.jsonl (one line per start), grouped by call."""
    calls = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            k = (r["policy"], r["seed"], r["num_eval"], r["nontrivial"], r["eval_chunk"], r["distractor"], r["goal_offset"], r["time"])
            c = calls.setdefault(k, dict(policy=r["policy"], seed=r["seed"], num_eval=r["num_eval"], nontrivial=r["nontrivial"],
                                         eval_chunk=r["eval_chunk"], distractor=r["distractor"], goal_offset=r["goal_offset"],
                                         rows=[], success=[], moved_cube=[], moved_eff=[], logged_rate=float("nan")))
            c["rows"].append(r["row"]); c["success"].append(r["success"])
            c["moved_cube"].append(r.get(f"moved_{CUBE}", np.nan)); c["moved_eff"].append(r.get(f"moved_{EFF}", np.nan))
    return [{k: (np.asarray(v) if isinstance(v, list) else v) for k, v in c.items()} for c in calls.values()]


def eval_sets(path, cols, h5, cache):
    """The latest complete start set per (policy, n, standard / nontrivial, distractor, seed) in one run's logs.

    A set evaluated in chunks (+eval_chunk=i/n) is complete when every chunk is there; the latest call per chunk is
    used. Each set: success, moved_cube, moved_eff per start."""
    path = Path(path)
    jl = path.with_suffix(".starts.jsonl")
    if jl.exists():
        calls = read_jsonl(jl)
        src = jl.name
    elif path.exists():
        calls = parse_log(path)
        for c in calls:
            c["rows"] = rebuild_rows(c, cols, h5, cache)
            if len(c["rows"]) != len(c["success"]):
                print(f"NOTE: {path}: {c['policy']} n={c['num_eval']} chunk '{c['eval_chunk']}': {len(c['success'])} successes "
                      f"for {len(c['rows'])} rebuilt starts; skipped")
                c["rows"] = None
                continue
            c["moved_cube"] = displacement(cols["cube"][:, :3], c["goal_offset"])[c["rows"]]
            c["moved_eff"] = displacement(cols["eff"], c["goal_offset"])[c["rows"]]
        calls = [c for c in calls if c.get("rows") is not None]
        src = path.name
    else:
        return []
    groups = {}
    for c in calls:  # file order = time order: later calls replace earlier ones of the same chunk
        k = (c["policy"], c["num_eval"], c["nontrivial"], c["distractor"], c["seed"], c["goal_offset"])
        groups.setdefault(k, {})[c["eval_chunk"]] = c
    sets = []
    for (policy, n, nontriv, dis, seed, off), chunks in groups.items():
        if "" in chunks:
            parts = [chunks[""]]
        else:
            total = {int(c.split("/")[1]) for c in chunks}
            nn = max(total)
            if not all(f"{i}/{nn}" in chunks for i in range(nn)):
                print(f"NOTE: {src}: {policy} n={n} has chunks {sorted(chunks)} only; skipped")
                continue
            parts = [chunks[f"{i}/{nn}"] for i in range(nn)]
        cat = lambda k: np.concatenate([np.asarray(p[k]) for p in parts])
        rates = [p["logged_rate"] for p in parts]
        sets.append(dict(policy=policy, n=n, kind="nontrivial" if nontriv else "standard", distractor=dis, seed=seed,
                         source=src, success=cat("success").astype(bool), moved_cube=cat("moved_cube"), moved_eff=cat("moved_eff"),
                         logged_rate=float(np.mean(rates)) if np.all(np.isfinite(rates)) else float("nan")))
    return sets


def split_success(s):
    """Success per split of one start set, with Wilson intervals."""
    mc, ok = s["moved_cube"], s["success"]
    splits = [("all", np.ones(len(ok), bool)), ("cube in place", mc <= RADIUS), ("cube moves", mc > RADIUS)]
    edges = list(BINS) + [np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        name = f"moves {100 * lo:.0f}-{100 * hi:.0f} cm" if np.isfinite(hi) else f"moves > {100 * lo:.0f} cm"
        splits.append((name, (mc > lo) & (mc <= hi)))
    out = {}
    for name, m in splits:
        k, n = int(ok[m].sum()), int(m.sum())
        lo, hi = wilson(k, n)
        out[name] = dict(k=k, n=n, rate=100 * k / n if n else float("nan"), ci=[100 * lo, 100 * hi])
    return out


# ------------------------------------------------------------------------------------------------------ figures
def colours(xy, lo, hi):
    t = np.clip((xy - lo) / (hi - lo), 0, 1)
    return np.stack([0.15 + 0.8 * t[:, 0], 0.15 + 0.7 * t[:, 1], 0.95 - 0.8 * t[:, 0]], 1)


def probe_figure(results, d, order, out):
    """Rows: the cube, the effector; columns: truth, then each model's read-out (top-down x-y, held-out frames)."""
    plt = plt_()
    names = list(results)
    fig, axes = plt.subplots(2, len(names) + 1, figsize=(3.0 * (len(names) + 1), 6.6), squeeze=False, constrained_layout=True)
    for i, (key, label) in enumerate((("cube", "cube position"), ("eff", "effector"))):
        true = d[key][order][1::2][:, :2]
        lo, hi = true.min(0), true.max(0)
        pad = 0.08 * (hi - lo)
        c = colours(true, lo, hi)
        for j in range(len(names) + 1):
            ax = axes[i, j]
            xy = true if j == 0 else results[names[j - 1]]["pred"][key][:, :2]
            ax.scatter(xy[:, 0], xy[:, 1], c=c, s=5, linewidths=0)
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1]); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"True {label}" if j == 0 else f"{names[j - 1]}\n{label} R² {results[names[j - 1]]['probe'][label]:.3f}",
                         fontsize=9.5)
    fig.suptitle("Cube and effector x-y read out linearly from the latent (held-out episodes), coloured by the true x-y", fontsize=11)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def dist_figure(results, out):
    plt = plt_()
    names = list(results)
    fig, axes = plt.subplots(len(names), 2, figsize=(8.5, 3.2 * len(names)), squeeze=False, constrained_layout=True)
    for i, n in enumerate(names):
        pts, g = results[n]["pts"], results[n]["goal"]
        for j, (col, label, key) in enumerate(((0, "cube's distance to its goal position (m)", "cube"),
                                               (1, "effector's distance to its goal position (m)", "arm"))):
            ax = axes[i, j]
            ax.hexbin(pts[:, col], pts[:, 2], gridsize=45, bins="log", cmap="viridis", mincnt=1,
                      extent=(0, np.quantile(pts[:, col], 0.995), 0, np.quantile(pts[:, 2], 0.995)))
            other = "rho_cube|arm" if key == "cube" else "rho_arm|cube"
            ax.set_title(f"{n}: ρ = {g['rho_cube' if key == 'cube' else 'rho_eff']:.2f}, "
                         f"partial ({'given arm' if key == 'cube' else 'given cube'}) = {g[other]:.2f}", fontsize=9.5)
            ax.set_xlabel(label, fontsize=9)
            ax.set_ylabel("latent distance to goal\n(÷ its median per goal)", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("The planner's cost against the physical distance to the goal frame", fontsize=11)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def variance_figure(results, out):
    plt = plt_()
    names, sets = list(results), ["cube", "arm", "cube+arm", "cube+arm+vel"]
    x = np.arange(len(names))
    wid = 0.8 / len(sets)
    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(names)), 4.2), constrained_layout=True)
    colors = ("#c0504d", "#3b6fb6", "#6a4c93", "#8a8a8a")
    for k, s in enumerate(sets):
        xs = x + (k - (len(sets) - 1) / 2) * wid
        lin = [max(results[n]["variance"][s], 0) for n in names]
        mlp = [max(results[n]["variance"][s + " (MLP)"], 0) for n in names]
        ax.bar(xs, mlp, wid, color=colors[k], alpha=0.35)
        bars = ax.bar(xs, lin, wid * 0.55, color=colors[k], label=s)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in lin], fontsize=7, padding=1)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("share of latent variance explained\n(held-out R², pooled over dimensions)")
    ax.set_title("How much of the latent the true state accounts for\n(narrow bar = linear, labelled; wide pale bar = MLP)", fontsize=10)
    ax.legend(fontsize=8, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def lag_figure(curves, out):
    """D(k) against the lag k for every model, with the true state and the pixels as references."""
    plt = plt_()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, (tag, title) in zip(axes, (("", "planner's metric (z as is)"), ("std ", "every coordinate at unit variance"))):
        for label, c in curves.items():
            ref = label.startswith("(")
            style = dict(color="k", ls="--") if label == "(true state)" else dict(color="0.55", ls=":") if ref else {}
            ax.plot(LAGS, [c[f"{tag}D{k}"] for k in LAGS], marker="o", ms=3, lw=1.4, label=label, **style)
        ax.axvline(STRIDE, color="0.85", lw=0.8, zorder=0)
        ax.set_xlabel("lag (env steps; one planner step = 5)")
        ax.set_ylabel("mean squared distance at that lag\n÷ that of two random frames")
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("How fast the representation moves: distance between frames of one trajectory against their lag", fontsize=11)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def success_figure(table, out):
    plt = plt_()
    groups = sorted({(r["n"], r["kind"], r["distractor"]) for r in table}, key=lambda g: (g[1] != "standard", g[0], g[2]))
    fig, axes = plt.subplots(1, len(groups), figsize=(6.5 * len(groups), 4.4), squeeze=False, constrained_layout=True)
    for ax, (n, kind, dis) in zip(axes[0], groups):
        rows = [r for r in table if (r["n"], r["kind"], r["distractor"]) == (n, kind, dis)]
        splits = list(rows[0]["splits"])
        x = np.arange(len(splits))
        wid = 0.8 / len(rows)
        for k, r in enumerate(rows):
            v = [r["splits"][s]["rate"] for s in splits]
            err = np.array([[r["splits"][s]["rate"] - r["splits"][s]["ci"][0], r["splits"][s]["ci"][1] - r["splits"][s]["rate"]]
                            for s in splits]).T
            name = r["label"] if r["policy"] == "random" else f"{r['label']} · {Path(r['policy']).stem}"
            ax.bar(x + (k - (len(rows) - 1) / 2) * wid, v, wid, yerr=np.clip(np.nan_to_num(err), 0, None), capsize=2, label=name,
                   error_kw=dict(lw=0.8))
        ax.set_xticks(x, [f"{s}\n(n={rows[0]['splits'][s]['n']})" for s in splits], fontsize=7.5)
        ax.set_ylim(0, 105)
        ax.set_ylabel("success %")
        ax.set_title(f"{n} starts, {kind}" + (f", distractor {dis}" if dis else "") + " (95% Wilson intervals)", fontsize=10)
        ax.legend(fontsize=7.5, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Planning success by what the goal asks of the cube (success = cube within 4 cm of its goal position)", fontsize=11)
    fig.savefig(out, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="*", default=[], help="Label=run[:checkpoint]")
    ap.add_argument("--h5", default=None, help="dataset (default $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5)")
    ap.add_argument("--windows", type=int, default=500, help="eval-like windows of 6 frames (start, +5, ..., +25)")
    ap.add_argument("--goals", type=int, default=50, help="goal frames for the goal-distance correlations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lag-windows", type=int, default=200,
                    help="windows that get extra frames at start + 1, 2, 3 for the lag curve's short lags (D1-D3)")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--mlp-probe", action="store_true", help="also read the state out of z with a 2-layer MLP")
    ap.add_argument("--eval-logs", nargs="*", default=None,
                    help="Label=results file; default: $STABLEWM_HOME/<run>/ogb_cube_results.txt per run + the random policy's")
    ap.add_argument("--no-success", action="store_true", help="skip the success split")
    ap.add_argument("--out", default=str(HERE / "cube_probe"))
    a = ap.parse_args()
    home = os.environ.get("STABLEWM_HOME", ".")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h5 = a.h5 or os.path.join(home, "datasets", "ogbench", "cube_single_expert.h5")
    specs = [parse(s) for s in a.runs]
    for s in specs:
        assert not s["noise"] and not s["row"], f"{s['spec']}: expected Label=run[:checkpoint]"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    def tick(msg):
        print(f"  [{time.time() - t0:7.1f}s] {msg}", flush=True)

    cols, d = load(h5, a.windows, a.seed, a.lag_windows)
    n = len(d["pixels"])
    order = split_order(d["ep"], a.seed)
    goals = np.random.default_rng(a.seed + 1).choice(d["win"][~d["trivial"], -1], min(a.goals, int((~d["trivial"]).sum())), replace=False)
    print(f"{len(d['win'])} windows, {n} frames from {h5}, device {device}; the cube moves > {100 * RADIUS:.0f} cm in "
          f"{100 * (~d['trivial']).mean():.0f}% of the windows; {len(goals)} goal frames", flush=True)

    table, results, curves = [], {}, {}

    def report(label, ckpt, r):
        row = dict(label=label, checkpoint=ckpt, **{f"probe {k}": v for k, v in r.get("probe", {}).items()})
        for part in ("variance", "goal", "window", "spectrum", "lag"):
            row.update({f"{part} {k}": v for k, v in r.get(part, {}).items()})
        table.append(row)
        line = f"{label[:24]:24s} "
        if "probe" in r:
            p = r["probe"]
            line += f"probe R2: cube {p['cube']:.3f} (pos {p['cube position']:.3f}, yaw {p['cube yaw']:.3f})  " \
                    f"arm {p['arm']:.3f} (eff {p['effector']:.3f}, grip {p['gripper']:.3f})  joints {p['arm joints']:.3f}" + ("\n" + " " * 25 if "lag" in r else "")
        if "lag" in r:
            curves[label] = c = r["lag"]
            line += ("lag curve D(k) " + " ".join(f"{k}:{c[f'D{k}']:.2f}" for k in LAGS) + f"  D5/D25 {c['D5/D25']:.2f}"
                     + f"  | unit-var coords " + " ".join(f"{k}:{c[f'std D{k}']:.2f}" for k in (1, STRIDE, GOAL_OFFSET))
                     + f"  D5/D25 {c['std D5/D25']:.2f}")
        if "goal" in r:
            g, v, w = r["goal"], r["variance"], r["window"]
            line += (f"\n{'':24s} cost vs cube rho {g['rho_cube']:.2f} (given arm {g['rho_cube|arm']:.2f})  vs arm rho {g['rho_eff']:.2f} "
                     f"(given cube {g['rho_arm|cube']:.2f})  | along windows: steps rho {w['rho_steps cube moves']:.2f} (cube moves) / "
                     f"{w['rho_steps cube in place']:.2f} (in place), cube-dist rho {w['rho_cubedist cube moves']:.2f}"
                     f"\n{'':24s} variance explained lin/MLP: cube {v['cube']:.2f}/{v['cube (MLP)']:.2f}  arm {v['arm']:.2f}/{v['arm (MLP)']:.2f}  "
                     f"cube+arm {v['cube+arm']:.2f}/{v['cube+arm (MLP)']:.2f}  +vel {v['cube+arm+vel']:.2f}/{v['cube+arm+vel (MLP)']:.2f}  "
                     f"(cube unique {v['cube unique (MLP)']:.2f}, arm unique {v['arm unique (MLP)']:.2f})  "
                     f"erank {r['spectrum']['erank']:.0f}")
        print(line, flush=True)

    # the true state (each column at unit variance) and the pixels themselves: references for the lag curve and probes
    s, sf = state_matrix(d), state_matrix(d["fine"])
    mu, sd = s.mean(0), s.std(0).clamp_min(1e-8)
    report("(true state)", "", dict(lag=lag_curve((s - mu) / sd, (sf - mu) / sd, d)))
    px = pixel_features(d["pixels"])
    report("(pixels 32x32)", "", dict(probe=probes(px, d, order, False)[0], lag=lag_curve(px, pixel_features(d["fine"]["pixels"]), d)))
    tick("references (true state, pixels) done")

    import stable_worldmodel as swm
    for s in specs:
        ckpt = find_checkpoint(s["run"], s["ckpt"])
        if ckpt is None:
            print(f"SKIP {s['spec']}: no checkpoint under $STABLEWM_HOME/checkpoints/{s['run']}", flush=True)
            continue
        model = swm.wm.utils.load_pretrained(ckpt).to(device).eval().requires_grad_(False)
        tick(f"{s['col']}: checkpoint loaded")
        te = time.time()
        z = encode(model, d["pixels"], None, device, a.batch, a.seed)[0]
        zf = encode(model, d["fine"]["pixels"], None, device, a.batch, a.seed)[0]
        tick(f"{s['col']}: encoded {len(z) + len(zf)} frames ({(len(z) + len(zf)) / (time.time() - te):.0f} frames/s)")
        del model
        pr, pred = probes(z, d, order, a.mlp_probe)
        tick(f"{s['col']}: probes" + (" (with MLP)" if a.mlp_probe else ""))
        var = variance(z, d, order)
        tick(f"{s['col']}: variance (linear + MLP)")
        g, pts = goal_distance(z, d, goals, keep_pts=10)
        tick(f"{s['col']}: goal distance")
        r = dict(probe=pr, pred=pred, variance=var, goal=g, pts=pts, window=along_windows(z, d),
                 spectrum=spectrum(z), lag=lag_curve(z, zf, d))
        tick(f"{s['col']}: windows, spectrum, lag curve")
        results[s["col"]] = r
        report(s["col"], ckpt, r)

    # success split: the logged planning evaluations of each run, and the random policy's
    success = []
    if not a.no_success:
        logs = [(s["col"], os.path.join(home, s["run"], "ogb_cube_results.txt")) for s in specs]
        logs.append(("random", os.path.join(home, "random", "ogb_cube_results.txt")))
        if a.eval_logs is not None and len(a.eval_logs):
            logs = [tuple(x.split("=", 1)) for x in a.eval_logs]
        cache = {}
        for label, path in logs:
            sets = eval_sets(path, cols, h5, cache)
            if not sets:
                print(f"no planning results at {path}", flush=True)
            for st in sets:
                sp = split_success(st)
                success.append(dict(label=label, policy=st["policy"], n=st["n"], kind=st["kind"], distractor=st["distractor"],
                                    seed=st["seed"], source=st["source"], logged_rate=st["logged_rate"], splits=sp))
                check = "" if not np.isfinite(st["logged_rate"]) else \
                    ("" if abs(st["logged_rate"] - sp["all"]["rate"]) < 0.05 else f"  (MISMATCH: logged {st['logged_rate']:.1f}%)")
                print(f"{label[:20]:20s} {st['policy'][:46]:46s} n={st['n']:<4d} {st['kind']:10s} {st['distractor']:6s} " +
                      "  ".join(f"{k} {v['rate']:.0f}% ({v['k']}/{v['n']})" for k, v in sp.items()) + check, flush=True)

    if not a.no_success:
        tick("success split")
    json.dump(dict(table=table, success=success, lag_windows=len(d["fine"]["win"]), windows=len(d["win"]), frames=n, goals=len(goals),
                   cube_moves_share=float((~d["trivial"]).mean()), h5=h5), open(out / "cube_probe_metrics.json", "w"), indent=1)
    written = ["cube_probe_metrics.json"]
    if results:
        probe_figure(results, d, order, out / "cube_probe_probe.png")
        dist_figure(results, out / "cube_probe_dist.png")
        variance_figure(results, out / "cube_probe_variance.png")
        lag_figure(curves, out / "cube_probe_lag.png")
        written += ["cube_probe_{probe,dist,variance,lag}.png"]
        np.savez_compressed(out / "cube_probe_data.npz", cube=d["cube"], eff=d["eff"], win=d["win"], trivial=d["trivial"],
                            order=order, **{f"{k}|{lab}": v for lab, r in results.items() for k, v in
                                            (("pred_cube", r["pred"]["cube"]), ("pred_eff", r["pred"]["eff"]), ("dist_pts", r["pts"]))})
        written.append("cube_probe_data.npz")
    if success:
        success_figure(success, out / "cube_probe_success.png")
        written.append("cube_probe_success.png")
    print(f"wrote {out}/: {', '.join(written)}")


if __name__ == "__main__":
    main()
