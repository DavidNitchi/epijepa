"""How much of the expert's action is a function of the state, on the Cube data train.py sees (CPU, numpy + h5py).

latent_act scores the latent change z_{t+1} - z_t against action-centred features of (z_t, a_t):

    h_c(z_i, a_i) = h(z_i, a_i) - mean_j h(z_i, a_j)          (epiplexity.action_centred)

The mean runs over the OTHER rows' actions in the batch, i.e. over the marginal action distribution, not over the
actions this state could have received. The score's guarantee (only the consequences of actions earn credit)
assumes that actions vary independently of the state. When the action is a function of the state, a_i = pi(s_i),
h_c(z_i, a_i) becomes a function of z_i alone. The score then pays for anything predictable from the state that the
expert's action correlates with, not only for what the action causes. This script measures how close
cube_single_expert is to that case: the held-out R^2 of the action from the true state.

  R^2(a | s)        share of the action's variance that the state determines. 1 - R^2 is the part that varies
                    independently of the state, the only part the centring can use as intended.

The target is the normalised action block the score sees, a_t .. a_{t+K-1} (K = frameskip 5), reported as the mean
over the block, per step of the block and per action dimension. The conditioning sets, all at frame t (the score's
input frame):

  pose_t              cube xyz, cube yaw (sin, cos of 4x), effector xyz, gripper opening, arm joints (sin, cos):
                      what one frame shows, so the most a single-frame z_t can know
  pose_t-K, pose_t    two frames one planner step apart (adds the direction of motion)
  pose_t, qvel_t      the full physical state (qvel includes the cube's velocity)
  observation_t       the dataset's own observation vector (if the column exists)
  pose_t, a_t-1 blk   plus the previous action block: how smooth the expert's commands are
  pose_t, qvel_t, a_t-1 blk   the richest set: an upper estimate of what the state and history determine

Each fit is linear (ridge) and nonlinear (frozen random ELU features + ridge, the Observer of
action_identifiability.py), with the episodes split 70 / 15 / 15 into fit / ridge selection / scoring. The expert
may also condition on its task target, which is not in the state, so R^2 < 1 does not by itself mean the expert is
noisy: the target-driven part is unpredictable from the frame either way, and for the score it acts like
independent variation.

  python analysis/cube_policy_check.py                       # $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5
  python analysis/cube_policy_check.py --h5 /path/cube_single_expert.h5 --n 60000 --out results/cube_policy.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (compression filters of the dataset)
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from action_identifiability import Observer, valid_rows  # noqa: E402
from h5_cache import cached_columns  # noqa: E402

CUBE, YAW, QUAT = "privileged_block_0_pos", "privileged_block_0_yaw", "privileged_block_0_quat"
EFF, GRIP = "proprio_effector_pos", "proprio_gripper_opening"


def yaw_from_quat(q):
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# every column load() may read (those the h5 lacks are skipped): h5_cache.py caches them once per dataset
COLUMNS = ("ep_idx", "episode_idx", "action", CUBE, YAW, QUAT, EFF, GRIP, "proprio_joint_pos", "qpos", "qvel", "observation")


def load(path, cache_dir=None, workers=None, use_cache=True):
    """The columns this check needs, flattened to [N, d] float64 (ep as int64). Read through h5_cache: on a shared
    file system each chunk of the h5 is a separate slow read, so the columns are read once, in parallel, and kept."""
    with h5py.File(path, "r") as f:
        print(f"{path}: columns " + ", ".join(f"{k}{tuple(f[k].shape[1:])}" for k in sorted(f.keys())
                                              if isinstance(f[k], h5py.Dataset)), flush=True)
    c = cached_columns(path, COLUMNS, cache_dir, workers, use_cache)
    get = lambda k: c[k].reshape(len(c[k]), -1).astype(np.float64)
    ep_key = next(k for k in ("ep_idx", "episode_idx") if k in c)
    d = dict(ep=c[ep_key].reshape(-1).astype(np.int64), act=get("action"), cube=get(CUBE)[:, :3],
             eff=get(EFF)[:, :3], grip=get(GRIP)[:, :1])
    d["yaw"] = get(YAW)[:, 0] if YAW in c else yaw_from_quat(get(QUAT)[:, :4])
    if "proprio_joint_pos" in c:
        d["joints"] = get("proprio_joint_pos")
    else:
        print("NOTE: no proprio_joint_pos; the arm joints are qpos[:, :6]")
        d["joints"] = get("qpos")[:, :6]
    for k in ("qvel", "observation"):
        if k in c:
            d[k] = get(k)
        else:
            print(f"NOTE: no {k} column: the sets that need it are skipped")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", default=os.path.join(os.environ.get("STABLEWM_HOME", "."), "datasets", "ogbench",
                                                 "cube_single_expert.h5"))
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--n", type=int, default=60000, help="sampled frames t")
    ap.add_argument("--width", type=int, default=512, help="random features of the nonlinear observer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="also write the numbers to this json file")
    ap.add_argument("--workers", type=int, default=None, help="parallel readers of the h5 (default: the job's CPUs)")
    ap.add_argument("--cache-dir", default=None, help="where the h5's columns are kept (default $STABLEWM_HOME/cache)")
    ap.add_argument("--no-cache", action="store_true", help="read the h5 (in parallel) without reading or writing a cache")
    a = ap.parse_args()
    t0 = time.time()
    K = a.frameskip
    d = load(a.h5, a.cache_dir, a.workers, not a.no_cache)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    ep, act = d["ep"], d["act"]
    pose = np.concatenate([d["cube"], np.sin(4 * d["yaw"])[:, None], np.cos(4 * d["yaw"])[:, None], d["eff"], d["grip"],
                           np.sin(d["joints"]), np.cos(d["joints"])], 1)
    # frame t with the previous block (rows t-K .. t-1) and its own block (t .. t+K-1) in one episode, no NaN action
    rows = valid_rows(ep, act, K, K - 1, a.n, np.random.default_rng(a.seed))
    n = len(rows)
    # split by EPISODE: an expert's episode is one trajectory, so frames of a shared episode would let the fit recall it
    eps = np.unique(ep[rows])
    u = np.random.default_rng(a.seed + 1).random(int(eps.max()) + 1)
    side = u[ep[rows]]
    tr, va, te = np.nonzero(side < 0.7)[0], np.nonzero((side >= 0.7) & (side < 0.85))[0], np.nonzero(side >= 0.85)[0]
    amu, asd = np.nanmean(act, 0), np.nanstd(act, 0) + 1e-8          # the column normaliser's statistics

    def block(k):  # normalised action block starting k blocks after frame t: [n, K * a_dim]
        idx = rows[:, None] + k * K + np.arange(K)[None]
        return ((act[idx] - amu) / asd).reshape(n, -1)

    A0, Aprev = block(0), block(-1)
    ins = {"pose_t": pose[rows], "pose_t-K, pose_t": np.concatenate([pose[rows - K], pose[rows]], 1)}
    if "qvel" in d:
        ins["pose_t, qvel_t"] = np.concatenate([pose[rows], d["qvel"][rows]], 1)
    if "observation" in d:
        ins["observation_t"] = d["observation"][rows]
    ins["pose_t, a_t-1 blk"] = np.concatenate([pose[rows], Aprev], 1)
    if "qvel" in d:
        ins["pose_t, qvel_t, a_t-1 blk"] = np.concatenate([pose[rows], d["qvel"][rows], Aprev], 1)

    adim = act.shape[1]
    res = dict(h5=a.h5, n_frames=n, n_episodes=int(len(eps)), frameskip=K, action_dim=int(adim),
               action_std=asd.tolist(), split=dict(fit=len(tr), select=len(va), score=len(te)), fits={})
    print(f"{n} frames from {len(eps)} episodes (fit {len(tr)} / select {len(va)} / score {len(te)}); "
          f"action {adim}-d, block {K} x {adim} = {K * adim}-d", flush=True)
    print("\nheld-out R^2 of the action block a_t .. a_t+K-1 (1 - R^2: the part that varies independently of the set)")
    print(f"  {'':9s}{'given':28s} {'linear':>7s} {'nonlin':>7s}   nonlinear by block step    nonlinear by action dim")
    for name, x in ins.items():
        out = {}
        for kind, width in (("linear", 0), ("nonlinear", a.width)):
            r2 = Observer(width, a.seed).fit_eval(x, A0, tr, va, te)
            out[kind] = dict(mean=float(r2.mean()), per_step=r2.reshape(K, adim).mean(1).tolist(),
                             per_dim=r2.reshape(K, adim).mean(0).tolist())
        res["fits"][name] = out
        nl = out["nonlinear"]
        print(f"  [{time.time() - t0:6.0f}s] {name:28s} {out['linear']['mean']:7.3f} {nl['mean']:7.3f}   "
              + " ".join(f"{v:5.2f}" for v in nl["per_step"]) + "   " + " ".join(f"{v:5.2f}" for v in nl["per_dim"]), flush=True)
    base = res["fits"]["pose_t"]["nonlinear"]["mean"]
    print(f"\nfrom one frame's state, {100 * base:.0f}% of the action block's variance is determined and "
          f"{100 * (1 - base):.0f}% varies independently of it (nonlinear fit)")
    print(f"done in {time.time() - t0:.0f}s")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
