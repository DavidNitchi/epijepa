"""How much of the action is recoverable from the TRUE state, on the data train.py sees (CPU, numpy + h5py, minutes).

Two numbers decide what can keep the arm in the latent under moving distractors (train.py "Warm-up and floor"):
  IDM ceiling  mean held-out R^2 of the normalised frameskip action block a_t (the inverse-dynamics target; the
               `idm` train.py logs is ~1 - this R^2 at best) from the true state of two or three frames.
  rho          the action-explained part of the fingertip's change over k blocks, R^2(d | s_t, a) - R^2(d | s_t):
               the left side of the inequality 0.066 * lambda * rho > eps_A - eps_R (latent_act's push on the arm).
Plus an ALIGNMENT check: the IDM fit with the action rows shifted by -2..+2 steps against the frames. train.py's
windows (data_fast.py) pair frame t with action rows t .. t+frameskip-1; if a shift fits better than 0, every
action-conditioned arm is trained against misaligned actions.

The observer is a frozen random ELU layer plus ridge (closed form, chunked), like epiplexity.LatentReservoir, on
the raw inputs and their features; the ridge is picked on a validation split and R^2 reported on a test split.
For rho the random features see the state only; the actions enter linearly and multiplied by a small basis of the
configuration (1, sin, cos and their pairwise products, which contain the fingertip's Jacobian exactly), so the
"with actions" model nests the "without" one and the action's state-dependent effect is representable.
Angles enter as (sin, cos). Rows with NaN actions are dropped (train.py zeroes them).

  python worldmodel/analysis/action_identifiability.py                  # $STABLEWM_HOME/datasets/reacher.h5
  python worldmodel/analysis/action_identifiability.py --h5 /path/reacher.h5 --n 150000 --out ident.json
"""
import argparse
import json
import os
import time

import h5py
import numpy as np


def load(path, cols):
    with h5py.File(path, "r") as f:
        print(f"{path}: columns {sorted(f.keys())}", flush=True)
        out = {}
        for name, col in cols.items():
            if col in f:
                v = f[col][:]
                out[name] = (v.reshape(len(v), -1) if v.ndim > 1 else v).astype(np.float64 if v.ndim > 1 else v.dtype)
            else:
                print(f"  (no column {col!r}: the fits that need {name} are skipped)", flush=True)
    return out


def valid_rows(ep, act, lo, hi, n, rng):
    """n rows r with rows r-lo .. r+hi in one episode and no NaN action in that span."""
    N = len(ep)
    r = np.arange(lo, N - hi)
    ok = ep[r - lo] == ep[r + hi]
    bad = np.isnan(act).any(1)
    if bad.any():  # any NaN action within [r - lo, r + hi]
        c = np.concatenate([[0], np.cumsum(bad)])
        ok &= (c[r + hi + 1] - c[r - lo]) == 0
    r = r[ok]
    return np.sort(rng.choice(r, min(n, len(r)), replace=False))


class Observer:
    """Frozen random ELU features of standardised inputs, concatenated with the inputs; ridge fitted in chunks."""

    def __init__(self, width, seed):
        self.width, self.seed = width, seed

    def feats(self, x, e):
        z = (x - self.mu) / self.sd
        h = z @ self.w + self.b
        h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        parts = [z, h] + ([(e - self.emu) / self.esd] if e is not None else [])
        return np.concatenate(parts + [np.ones((len(z), 1))], 1)

    def fit_eval(self, x, y, tr, va, te, extra=None, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), chunk=20000):
        """Held-out R^2 per target dim; x goes through the random layer, extra (if any) enters the ridge as is."""
        rng = np.random.default_rng(self.seed)
        self.mu, self.sd = x[tr].mean(0), x[tr].std(0) + 1e-8
        self.w = rng.standard_normal((x.shape[1], self.width)) / np.sqrt(x.shape[1])
        self.b = rng.uniform(-1, 1, self.width)
        if extra is not None:
            self.emu, self.esd = extra[tr].mean(0), extra[tr].std(0) + 1e-8
        ym, ys = y[tr].mean(0), y[tr].std(0) + 1e-12
        yn = (y - ym) / ys
        d = x.shape[1] + self.width + 1 + (extra.shape[1] if extra is not None else 0)
        G, B = np.zeros((d, d)), np.zeros((d, y.shape[1]))
        for i in range(0, len(tr), chunk):
            j = tr[i:i + chunk]
            f = self.feats(x[j], extra[j] if extra is not None else None)
            G += f.T @ f; B += f.T @ yn[j]
        scale = np.trace(G) / d
        fva = self.feats(x[va], extra[va] if extra is not None else None)
        fte = self.feats(x[te], extra[te] if extra is not None else None)

        def r2(f, idx, W):
            e = ((f @ W - yn[idx]) ** 2).mean(0)
            return 1 - e / yn[idx].var(0)

        best = max(lams, key=lambda lam: r2(fva, va, np.linalg.solve(G + lam * scale * np.eye(d), B)).mean())
        W = np.linalg.solve(G + best * scale * np.eye(d), B)
        return r2(fte, te, W)  # per target dimension


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", default=os.path.join(os.environ.get("STABLEWM_HOME", "."), "datasets", "reacher.h5"))
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--n", type=int, default=150000, help="windows (70%% train, 15%% val, 15%% test)")
    ap.add_argument("--width", type=int, default=512, help="random features of the observer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="also write the numbers to this json file")
    a = ap.parse_args()
    t0 = time.time()
    K = a.frameskip
    d = load(a.h5, dict(ep="ep_idx", act="action", q="qpos", v="qvel", tip="finger_pos"))
    assert "q" in d and "act" in d and "tip" in d, "needs the qpos, action and finger_pos columns"
    ep, act = d["ep"], d["act"]
    ang = np.concatenate([np.sin(d["q"]), np.cos(d["q"])], 1)        # the arm's configuration, wrap-free
    has_v = "v" in d
    SH = 2                                                            # alignment shifts -SH .. SH
    H = 3                                                             # longest horizon, in blocks
    rows = valid_rows(ep, act, K + SH, H * K + SH + K, a.n, np.random.default_rng(a.seed))
    n = len(rows)
    perm = np.random.default_rng(a.seed + 1).permutation(n)
    tr, va, te = perm[: int(0.7 * n)], perm[int(0.7 * n): int(0.85 * n)], perm[int(0.85 * n):]
    amu, asd = np.nanmean(act, 0), np.nanstd(act, 0) + 1e-8           # the column normaliser's statistics

    def block(r, s=0, k=0):  # normalised action block of frame t + k*K, shifted by s rows: [n, K * a_dim]
        idx = r[:, None] + k * K + s + np.arange(K)[None]
        return ((act[idx] - amu) / asd).reshape(len(r), -1)

    def S(k):  # true configuration at frame t + k*K (k may be negative)
        return ang[rows + k * K]

    obs = Observer(a.width, a.seed)
    res = {"n_windows": n, "frameskip": K, "action_dim": int(act.shape[1]), "has_qvel": has_v}
    print(f"{n} windows, action block {K} x {act.shape[1]} = {K * act.shape[1]}-d, qvel: {has_v}", flush=True)

    # ---- IDM ceilings: R^2 of a_t (block 0) from the true state around it
    A0 = block(rows)
    ins = {"(s_t, s_t+1)": np.concatenate([S(0), S(1)], 1),
           "(s_t-1, s_t, s_t+1)": np.concatenate([S(-1), S(0), S(1)], 1)}
    if has_v:
        ins["(s_t, v_t, s_t+1)"] = np.concatenate([S(0), d["v"][rows], S(1)], 1)
        ins["(s_t, v_t, s_t+1, v_t+1)"] = np.concatenate([S(0), d["v"][rows], S(1), d["v"][rows + K]], 1)
    res["idm"] = {}
    print("\nIDM ceiling: held-out R^2 of the action block a_t (train.py logs idm ~ 1 - R^2 at best)")
    for name, x in ins.items():
        r2 = obs.fit_eval(x, A0, tr, va, te)
        per_step = r2.reshape(K, -1).mean(1)
        res["idm"][name] = dict(mean=float(r2.mean()), per_step=per_step.tolist(), per_dim=r2.tolist())
        print(f"  {name:28s} mean R^2 {r2.mean():6.3f}   by action step in the block: "
              + " ".join(f"{v:5.2f}" for v in per_step), flush=True)

    # ---- alignment: the richest IDM input against shifted action rows
    name = list(ins)[-1]
    res["alignment"] = {}
    print(f"\nAlignment: {name} -> action rows shifted by s (train.py uses s = 0)")
    for s in range(-SH, SH + 1):
        r2 = obs.fit_eval(ins[name], block(rows, s), tr, va, te).mean()
        res["alignment"][s] = float(r2)
        print(f"  s = {s:+d}   mean R^2 {r2:6.3f}", flush=True)
    best = max(res["alignment"], key=res["alignment"].get)
    print(f"  best shift {best:+d}" + ("" if best == 0 else "   <-- NOT 0: the action/frame pairing in training is off"))

    # ---- rho: action-explained part of the fingertip's change over k blocks
    res["rho"] = {}
    print("\nrho: R^2 of the fingertip change d = tip_{t+k} - tip_t with and without the k action blocks")
    s0 = S(0)
    iu, ju = np.triu_indices(s0.shape[1])
    basis = np.concatenate([np.ones((n, 1)), s0, s0[:, iu] * s0[:, ju]], 1)  # 1, s, and the pairwise products
    for k in range(1, H + 1):
        dtip = d["tip"][rows + k * K] - d["tip"][rows]
        acts = np.concatenate([block(rows, 0, j) for j in range(k)], 1)
        act_feats = (basis[:, :, None] * acts[:, None, :]).reshape(n, -1)  # a and a x (1, s, s s^T): J(s) a, exactly
        for cond, x in (("s_t", S(0)), ("s_t-1, s_t", np.concatenate([S(-1), S(0)], 1))):
            r_no = obs.fit_eval(x, dtip, tr, va, te).mean()
            r_a = obs.fit_eval(x, dtip, tr, va, te, extra=act_feats).mean()
            res["rho"][f"k={k} | {cond}"] = dict(without=float(r_no), with_actions=float(r_a), rho=float(r_a - r_no))
            print(f"  k = {k}  given {cond:11s}  R^2 {r_no:6.3f} -> {r_a:6.3f} with actions   rho = {r_a - r_no:6.3f}",
                  flush=True)
    print(f"\ndone in {time.time() - t0:.0f}s")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
