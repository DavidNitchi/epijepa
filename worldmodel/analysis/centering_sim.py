"""Does latent_act's action centring leak under a state-dependent policy, and does centring on the state fix it?
Synthetic, linear-Gaussian world; GPU or CPU, minutes; torch (+ matplotlib for the figure).

  python worldmodel/analysis/centering_sim.py --out results/centering_sim.json      # + results/centering_sim.png
  python worldmodel/analysis/centering_sim.py --seeds 4 --rhos 0 0.8 --no_ablation  # quick check

latent_act scores z_{t+1} - z_t against the features of (z_t, a_t) centred over the batch's actions,
psi(z, a) = phi(z, a) - mean_j phi(z, a_j) (epiplexity.action_centred). The baseline is the MARGINAL action
distribution, right only if actions ignore the state. The proposed fix subtracts the CONDITIONAL mean,
psi_c(z, a) = phi(z, a) - E[phi(z, a) | z], estimated per half-batch by a ridge of phi on chi(z), a second frozen
random feature map of z alone (epiplexity.state_centred). Then E[psi_c (z_{t+1} - z_t)^T] = E[psi_c delta_z^T] for
any policy, delta_z = E[z' | z, a] - E[z' | z]: what the action tells about the next latent beyond z.

World (B windows of T frames; rows z_t, a_t, z_{t+1} - z_t, window-major, as train.reg_rows builds them):
  agent       s in R^agent_dim (2), moved only by the action: s' = (1 - drift) s + beta * B a  (+ proc_noise)
  distractor  d in R^distractor_dim (2), rotates by omega per step (one plane per pair of dims) whatever the action: predictable, not controllable
  static      16-d, constant within a window;  noise  16-d, fresh every frame
  policy      a = rho * mu(s, d) + sqrt(1 - rho^2) eps,  mu = (K_s s + K_d d) / norm  (unit variance), so rho^2 ~
              R^2(a | state); --policy_on chooses what mu reads. rho = 0 is the randomised-action case
The latent z holds some of these components (`kinds`), each standardised and coded into D dims (random linear map,
or the tanh random code of smoke_test.py), then randomly rotated so every dimension mixes everything. Pairs put each
component in D/2 dims. lossy_mix codes s + d in the same 2 dims: entangled and lossy, the documented caveat.

Arms (features of the rows; all scored with epiplexity.heldout_score, the training size and readout):
  none       phi(z, a), uncentred (latent_delta)
  marginal   action_centred: the current latent_act
  cond_raw   phi minus its ridge prediction from chi(z), in-sample within each half: the proposal taken literally.
             It fails: phi varies mostly with z, the ridge leaves a shrunken copy of that z-part, and heldout_score's
             per-feature standardisation scales it back up, so the readout sees -z_t in the target (pays for noise)
  ctrl_raw   chi(z) as control columns next to phi in the target's ridge; scored on the phi block only. Same failure
  cond       state_centred: the marginal-centred features minus their ridge prediction from chi(z). The same
             phi - E[phi | z] (the marginal mean is a function of z), but the ridge only estimates the small part the
             policy makes predictable from z, which is 0 under randomised actions
  cond_oof   cond with out-of-fold residuals within each half (--folds)
  ctrl       chi(z) as control columns next to the marginal-centred features; scored on their block only
  oracle_pi  phi(z, a) - mean over draws a' ~ pi(. | s, d) of phi(z, a'): centring on the TRUE policy

What to read:
  distractor          S of a latent holding only the distractor: action-independent, so any credit is leakage
  agent+distractor - agent+static
                      what adding the distractor earns over adding inert content in the same dims: the direction the
                      score's gradient would push an encoder. ~0 for a selective score
  agent               the real signal; it shrinks as rho grows (less free action variation) for every arm
  static, noise       ~0 for every centred arm
The ablation sweeps chi's width and ridge at two policies, for the in-sample and out-of-fold conditional centring:
too little capacity leaves the leak, too much (in-sample) also removes part of the agent's signal.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "worldmodel"), str(ROOT)]
from epiplexity import CENTRE_RIDGE, ETA, RIDGE, LatentReservoir, StateReservoir, action_centred, heldout_score, state_centred  # noqa: E402

ARMS = ("none", "marginal", "cond_raw", "ctrl_raw", "cond", "cond_oof", "ctrl", "oracle_pi")
KINDS = ("agent", "distractor", "static", "noise", "agent+distractor", "agent+static", "agent+noise", "lossy_mix")


def world(rho, seed, args):
    """Components [B, T, k], actions [B, T, A] and the policy's mean rho * mu [B, T, A]. The draws do not depend on
    rho (same states, policy matrices and noise at every rho), so the rho sweep compares like with like."""
    g = torch.Generator().manual_seed(seed)
    B, T, A, na, nd = args.windows, args.frames, args.a_dim, args.agent_dim, args.distractor_dim
    assert nd % 2 == 0, "the distractor rotates in planes: --distractor_dim must be even"
    bmat = torch.randn(na, A, generator=g) / math.sqrt(A)
    ks, kd = torch.randn(A, na, generator=g), torch.randn(A, nd, generator=g)
    use_s, use_d = args.policy_on in ("both", "agent"), args.policy_on in ("both", "distractor")
    norm = math.sqrt(na * use_s + nd * use_d)  # unit-variance mu for unit-variance s and d
    rot = torch.zeros(nd, nd)  # one plane per pair of dims, plane j turning at omega * (1 + 0.3 j)
    for j in range(nd // 2):
        c, sn = math.cos(args.omega * (1 + 0.3 * j)), math.sin(args.omega * (1 + 0.3 * j))
        rot[2 * j:2 * j + 2, 2 * j:2 * j + 2] = torch.tensor([[c, -sn], [sn, c]])
    s, d = torch.randn(B, na, generator=g), torch.randn(B, nd, generator=g)
    eps = torch.randn(B, T, A, generator=g)
    proc = torch.randn(B, T, na + nd, generator=g) * args.proc_noise
    ss, dd, aa, mm = [], [], [], []
    for t in range(T):
        mu = rho * (use_s * s @ ks.T + use_d * d @ kd.T) / norm
        a = mu + math.sqrt(1 - rho ** 2) * eps[:, t]
        ss.append(s), dd.append(d), aa.append(a), mm.append(mu)
        s = (1 - args.drift) * s + args.beta * a @ bmat.T + proc[:, t, :na]
        d = d @ rot.T + proc[:, t, na:]
    comps = dict(agent=torch.stack(ss, 1), distractor=torch.stack(dd, 1),
                 static=torch.randn(B, 1, 16, generator=g).expand(B, T, 16),
                 noise=torch.randn(B, T, 16, generator=g))
    return comps, torch.stack(aa, 1), torch.stack(mm, 1)


def standardise(x):
    return (x - x.mean((0, 1))) / x.std((0, 1)).clamp_min(1e-6)


def latent(kind, comps, seed, ki, args):
    """z [B, T, D] for one kind; the code and rotation depend on (seed, kind) only, not on rho."""
    g = torch.Generator().manual_seed(10_000 * (seed + 1) + ki)
    D = args.z_dim

    def code(x, dim):
        x = standardise(x)
        if args.code == "linear":
            return x @ (torch.randn(x.shape[-1], dim, generator=g) / math.sqrt(x.shape[-1]))
        return torch.tanh(x @ (1.5 * torch.randn(x.shape[-1], dim, generator=g)) + torch.randn(dim, generator=g))

    if kind == "lossy_mix":
        z = code(standardise(comps["agent"]) + standardise(comps["distractor"]), D)
    elif "+" in kind:
        p, q = kind.split("+")
        z = torch.cat([code(comps[p], D // 2), code(comps[q], D - D // 2)], -1)
    else:
        z = code(comps[kind], D)
    return standardise(z) @ torch.linalg.qr(torch.randn(D, D, generator=g))[0]


def rows(x):
    """[B, T, k] -> the t = 0 .. T-2 rows, window-major (as train.reg_rows)."""
    return x[:, :-1].reshape(-1, x.shape[-1])


def ctrl_score(z, h, c, eta=ETA, lam=RIDGE):
    """heldout_score with chi(z) as extra (control) columns in each half's ridge; the symmetrised cross-product uses
    the phi rows of the two readouts only. Each block is standardised as heldout_score does (unit sd / sqrt(width))."""
    std = lambda x: (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-6) / math.sqrt(x.shape[1])
    x, z, p = torch.cat([std(h), std(c)], 1).double(), z.double(), h.shape[1]
    n, w = x.shape[0] // 2, []
    for xx, zz in ((x[:n], z[:n]), (x[n:], z[n:])):
        aug = torch.cat([xx, math.sqrt(lam * xx.shape[0] / x.shape[0]) * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)])
        q, r = torch.linalg.qr(aug, mode="reduced")
        w.append((torch.linalg.solve_triangular(r, q[: xx.shape[0]].T, upper=True) @ (zz - zz.mean(0)))[:p])
    m = w[0].T @ w[1]
    ev = torch.linalg.eigvalsh(0.5 * (m + m.T))
    return 0.5 * (ev.sign() * torch.log1p(eta * ev.abs())).sum() / math.log(2)


def arm_score(arm, z, a, y, mu, rho, lat, chi, args, lam_chi, gen):
    if arm == "none":
        h = lat(z, a)
    elif arm == "marginal":
        h = action_centred(lat, z, a)
    elif arm == "cond_raw":
        h = state_centred(lat, chi, z, a, lam=lam_chi, centre_actions=False)
    elif arm == "ctrl_raw":
        return ctrl_score(y, lat(z, a), chi(z))
    elif arm == "cond":
        h = state_centred(lat, chi, z, a, lam=lam_chi)
    elif arm == "cond_oof":
        h = state_centred(lat, chi, z, a, lam=lam_chi, folds=args.folds)
    elif arm == "ctrl":
        return ctrl_score(y, action_centred(lat, z, a), chi(z))
    elif arm == "oracle_pi":
        k = args.oracle_draws
        draws = mu + math.sqrt(1 - rho ** 2) * torch.randn(k, *a.shape, generator=gen).to(a.device)
        h = lat(z, a) - lat(z.expand(k, -1, -1), draws).mean(0)
    else:
        raise ValueError(arm)
    return heldout_score(y, h)


def r2_policy(comps, act):
    """Pooled OLS R^2 of the action on (s, d, 1): how much of the action the state determines."""
    x = torch.cat([rows(comps["agent"]), rows(comps["distractor"]), torch.ones(rows(act).shape[0], 1)], 1).double()
    y = rows(act).double()
    res = y - x @ torch.linalg.lstsq(x, y).solution
    return float(1 - res.pow(2).sum() / (y - y.mean(0)).pow(2).sum())


def summary(v):
    t = torch.tensor(v, dtype=torch.float64)
    return dict(mean=float(t.mean()), se=float(t.std() / math.sqrt(len(v))) if len(v) > 1 else float("nan"), vals=v)


def paired(a, b):
    return summary([x - y for x, y in zip(a, b)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.8, 0.95])
    p.add_argument("--seeds", type=int, default=64, help="batches per cell (each its own world draw)")
    p.add_argument("--seed", type=int, default=0, help="offset of the world seeds")
    p.add_argument("--windows", type=int, default=128)
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--z_dim", type=int, default=192)
    p.add_argument("--a_dim", type=int, default=10)
    p.add_argument("--agent_dim", type=int, default=2, help="factors of the action-driven agent")
    p.add_argument("--distractor_dim", type=int, default=2, help="factors of the distractor (even: rotating planes)")
    p.add_argument("--beta", type=float, default=0.3, help="action -> agent gain")
    p.add_argument("--omega", type=float, default=0.5, help="distractor rotation per step (rad)")
    p.add_argument("--drift", type=float, default=0.0, help="action-independent pull of the agent to 0, per step")
    p.add_argument("--proc_noise", type=float, default=0.0)
    p.add_argument("--policy_on", choices=("both", "agent", "distractor"), default="both")
    p.add_argument("--code", choices=("linear", "tanh"), default="linear")
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    p.add_argument("--arms", nargs="+", default=[a for a in ARMS if not a.endswith("_raw")], choices=ARMS,
                   help="default: all but the *_raw arms (they fail by ~90 bits on noise; see the docstring)")
    p.add_argument("--width", type=int, default=192, help="phi's width (training: 192)")
    p.add_argument("--reservoir_seed", type=int, default=4000)
    p.add_argument("--chi_width", type=int, default=64)
    p.add_argument("--chi_hidden", type=int, default=512)
    p.add_argument("--chi_seed", type=int, default=5000)
    p.add_argument("--lam_chi", type=float, default=CENTRE_RIDGE)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--oracle_draws", type=int, default=64)
    p.add_argument("--no_ablation", action="store_true")
    p.add_argument("--ablate_rhos", type=float, nargs="+", default=[0.0, 0.8])
    p.add_argument("--ablate_widths", type=int, nargs="+", default=[32, 64, 192, 512])
    p.add_argument("--ablate_lams", type=float, nargs="+", default=[0.001, 0.01, 0.1, 3.0])
    p.add_argument("--out", type=str, default=None, help="json path; the figure goes next to it (.png)")
    args = p.parse_args()

    if hasattr(os, "sched_getaffinity"):
        torch.set_num_threads(len(os.sched_getaffinity(0)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lat = LatentReservoir(args.z_dim, args.a_dim, args.width, args.reservoir_seed).to(dev).eval()
    chi = StateReservoir(args.z_dim, args.chi_width, args.chi_seed, args.chi_hidden).to(dev).eval()
    print(f"device={dev}  N={args.windows * (args.frames - 1)} rows  code={args.code}  policy_on={args.policy_on}  "
          f"drift={args.drift}  seeds={args.seeds}", flush=True)

    t0 = time.time()
    cells = {r: {k: {a: [] for a in args.arms} for k in args.kinds} for r in args.rhos}
    r2 = {r: [] for r in args.rhos}
    abl_kinds = [k for k in ("agent", "distractor", "agent+distractor", "agent+static") if k in args.kinds]
    abl_cfg = [(w, l) for w in args.ablate_widths for l in args.ablate_lams]
    abl_chi = {w: StateReservoir(args.z_dim, w, args.chi_seed, args.chi_hidden).to(dev).eval() for w in args.ablate_widths}
    abl = {r: {f"w{w}_l{l:g}": {k: {a: [] for a in ("cond", "cond_oof")} for k in abl_kinds} for w, l in abl_cfg}
           for r in ([] if args.no_ablation else args.ablate_rhos)}
    with torch.no_grad():
        for rho in sorted(set(args.rhos) | set(abl)):
            for i in range(args.seeds):
                seed = args.seed + i
                comps, act, mu = world(rho, seed, args)
                if rho in cells:
                    r2[rho].append(r2_policy(comps, act))
                a, m = rows(act).to(dev), rows(mu).to(dev)
                gen = torch.Generator().manual_seed(seed)
                for ki, kind in enumerate(args.kinds):
                    z = latent(kind, comps, seed, ki, args)
                    zt, y = rows(z).to(dev), (z[:, 1:] - z[:, :-1]).reshape(-1, z.shape[-1]).to(dev)
                    if rho in cells:
                        for arm in args.arms:
                            cells[rho][kind][arm].append(float(arm_score(arm, zt, a, y, m, rho, lat, chi, args, args.lam_chi, gen)))
                    if rho in abl and kind in abl_kinds:
                        for w, l in abl_cfg:
                            for arm in ("cond", "cond_oof"):
                                abl[rho][f"w{w}_l{l:g}"][kind][arm].append(
                                    float(arm_score(arm, zt, a, y, m, rho, lat, abl_chi[w], args, l, gen)))
            print(f"  rho={rho:g} done ({time.time() - t0:.0f}s)", flush=True)

    res = {r: {k: {a: summary(v) for a, v in kv.items()} for k, kv in rv.items()} for r, rv in cells.items()}
    S = lambda r, k, a: res[r][k][a]["mean"]
    has = lambda *ks: all(k in args.kinds for k in ks)

    # ---- tables
    for rho in args.rhos:
        print(f"\nrho={rho:g}  (pooled R^2 of a on (s, d) = {sum(r2[rho]) / len(r2[rho]):.2f})   held-out S, mean +- s.e. over {args.seeds} batches")
        print(f"  {'kind':18s}" + "".join(f"{a:>17s}" for a in args.arms))
        for kind in args.kinds:
            print(f"  {kind:18s}" + "".join(f"{S(rho, kind, a):9.2f} +-{res[rho][kind][a]['se']:5.2f}" for a in args.arms))
        if has("agent+distractor", "agent+static"):
            ex = {a: paired(cells[rho]["agent+distractor"][a], cells[rho]["agent+static"][a]) for a in args.arms}
            print(f"  {'excess (+d vs +st)':18s}" + "".join(f"{ex[a]['mean']:9.2f} +-{ex[a]['se']:5.2f}" for a in args.arms))

    derived = {}
    for rho in args.rhos:
        dr = derived[rho] = {}
        for arm in args.arms:
            e = dict()
            if has("distractor", "agent"):
                e["leak"] = S(rho, "distractor", arm) / S(rho, "agent", arm) if S(rho, "agent", arm) else float("nan")
            if has("agent+distractor", "agent+static"):
                e["excess"] = paired(cells[rho]["agent+distractor"][arm], cells[rho]["agent+static"][arm])
            if has("agent") and "oracle_pi" in args.arms:
                e["retention"] = S(rho, "agent", arm) / S(rho, "agent", "oracle_pi")
            dr[arm] = e

    # ---- verdicts: what the derivation predicts, pass/fail (tolerance: 3 s.e. or 10% of the agent's rho=0 score)
    verdicts = []

    def check(name, ok, detail):
        verdicts.append(dict(check=name, ok=bool(ok), detail=detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print("\nverdicts")
    r0, rmax = min(args.rhos), max(args.rhos)
    ref = abs(S(r0, "agent", "marginal")) if has("agent") and "marginal" in args.arms else 1.0
    tol = lambda se: max(3 * se, 0.1 * ref)
    if r0 == 0 and {"marginal", "cond"} <= set(args.arms):
        for kind in args.kinds:
            d = paired(cells[0.0][kind]["cond"], cells[0.0][kind]["marginal"])
            check(f"rho=0 cond = marginal on {kind}", abs(d["mean"]) < tol(d["se"]), f"diff {d['mean']:+.2f} +- {d['se']:.2f}")
    if has("distractor") and "marginal" in args.arms and rmax > 0 and args.policy_on != "agent":
        v = res[rmax]["distractor"]["marginal"]
        check(f"marginal credits the distractor at rho={rmax:g}", v["mean"] > tol(v["se"]),
              f"S {v['mean']:.2f} +- {v['se']:.2f} (rho=0: {S(r0, 'distractor', 'marginal'):.2f})")
    # the excess is not exactly 0 without leakage (the distractor's motion changes the target's spread): its no-leak
    # baseline is marginal's at rho = 0, where that centring is exact
    base = derived[r0]["marginal"]["excess"]["mean"] if r0 == 0 and "marginal" in args.arms and has("agent+distractor", "agent+static") else 0.0
    for arm in ("cond_raw", "ctrl_raw", "cond", "cond_oof", "ctrl", "oracle_pi"):
        if arm not in args.arms:
            continue
        for kind in [k for k in ("distractor", "static", "noise") if k in args.kinds]:
            worst = max(args.rhos, key=lambda r: abs(S(r, kind, arm)))
            v = res[worst][kind][arm]
            check(f"{arm} does not credit {kind} (worst rho={worst:g})", abs(v["mean"]) < tol(v["se"]),
                  f"S {v['mean']:.2f} +- {v['se']:.2f}")
        if has("agent+distractor", "agent+static"):
            worst = max(args.rhos, key=lambda r: abs(derived[r][arm]["excess"]["mean"] - base))
            e = derived[worst][arm]["excess"]
            check(f"{arm}: adding the distractor earns no more than at rho=0 (worst rho={worst:g})",
                  abs(e["mean"] - base) < tol(e["se"]), f"excess {e['mean']:+.2f} +- {e['se']:.2f} vs {base:+.2f}")
    if has("agent") and "cond" in args.arms:
        check(f"cond keeps the agent's signal at rho={rmax:g}", S(rmax, "agent", "cond") > tol(res[rmax]["agent"]["cond"]["se"]),
              f"S {S(rmax, 'agent', 'cond'):.2f} (oracle_pi {S(rmax, 'agent', 'oracle_pi') if 'oracle_pi' in args.arms else float('nan'):.2f}, "
              f"marginal {S(rmax, 'agent', 'marginal') if 'marginal' in args.arms else float('nan'):.2f})")

    # ---- ablation
    abl_res = {}
    for rho, cfgs in abl.items():
        print(f"\nablation rho={rho:g}: chi width x ridge   agent / distractor / excess(+d vs +st), mean over {args.seeds}")
        abl_res[rho] = {}
        for cfg, kv in cfgs.items():
            out = abl_res[rho][cfg] = {k: {a: summary(v) for a, v in av.items()} for k, av in kv.items()}
            line = f"  {cfg:12s}"
            for arm in ("cond", "cond_oof"):
                ag = out.get("agent", {}).get(arm, {}).get("mean", float("nan"))
                di = out.get("distractor", {}).get(arm, {}).get("mean", float("nan"))
                ex = (paired(kv["agent+distractor"][arm], kv["agent+static"][arm])["mean"]
                      if "agent+distractor" in kv and "agent+static" in kv else float("nan"))
                line += f"   {arm}: {ag:7.2f} / {di:6.2f} / {ex:+6.2f}"
            print(line)

    print(f"\n{time.time() - t0:.0f}s", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(args=vars(args), device=dev, r2_policy={r: summary(v) for r, v in r2.items()}, cells=res,
                       derived=derived, verdicts=verdicts, ablation=abl_res), open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")
        try:
            plot(args, res, derived, str(Path(args.out).with_suffix(".png")))
        except ImportError:
            print("matplotlib missing: no figure")


# fixed categorical order (one hue per arm, never cycled), text in neutral inks
COLORS = dict(none="#8a8a8a", marginal="#f47230", cond_raw="#f2a600", ctrl_raw="#ee7fac", cond="#257de0",
              cond_oof="#00b894", ctrl="#6a4ce2", oracle_pi="#191919")
STYLE = dict(none=":", cond_raw=":", ctrl_raw=":", oracle_pi="--")


def plot(args, res, derived, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = []
    if "distractor" in args.kinds:
        panels.append(("distractor only (any credit is leakage)",
                       lambda r, a: (res[r]["distractor"][a]["mean"], res[r]["distractor"][a]["se"])))
    if {"agent+distractor", "agent+static"} <= set(args.kinds):
        panels.append(("agent+distractor − agent+static",
                       lambda r, a: (derived[r][a]["excess"]["mean"], derived[r][a]["excess"]["se"])))
    if "agent" in args.kinds:
        panels.append(("agent only (the real signal)", lambda r, a: (res[r]["agent"][a]["mean"], res[r]["agent"][a]["se"])))
    if not panels:
        return
    ink, ink2 = "#191919", "#666666"
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8), squeeze=False)
    rhos = sorted(args.rhos)
    for ax, (title, get) in zip(axes[0], panels):
        for arm in args.arms:
            m, se = zip(*(get(r, arm) for r in rhos))
            ax.errorbar(rhos, m, yerr=[2 * s for s in se], color=COLORS[arm], ls=STYLE.get(arm, "-"), lw=2, marker="o",
                        ms=5, capsize=0, elinewidth=1, label=arm)
        ax.axhline(0, color=ink2, lw=0.8)
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.set_xlabel("policy dependence ρ  (R²(a | state) ≈ ρ²)", fontsize=9, color=ink2)
        ax.tick_params(colors=ink2, labelsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
    axes[0][0].set_ylabel("held-out score S (bits), ± 2 s.e.", fontsize=9, color=ink2)
    axes[0][-1].legend(frameon=False, fontsize=8, labelcolor=ink, loc="best")
    fig.suptitle(f"State-conditional vs marginal action centring  ·  code={args.code}, policy_on={args.policy_on}, "
                 f"drift={args.drift:g}, {args.seeds} batches/point", fontsize=10, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
