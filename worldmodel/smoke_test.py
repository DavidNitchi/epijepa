"""CPU smoke test for train.py's regulariser plumbing: no dataset, no GPU, a few seconds.

  python worldmodel/smoke_test.py

Builds the real LeWM (epi arm) from config/train, feeds it a tiny random batch, and checks for every
loss.epi.target that the score rows are paired within a window, the score is finite and positive, and the
gradient reaches the frames it should. scripts/setup_rorqual_env.sh runs this after installing the env.
"""
import sys
from pathlib import Path

import hydra
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402
from epiplexity import (LatentReservoir, Reservoir, StateReservoir, dynamics_epiplexity, epiplexity,  # noqa: E402
                        heldout_score, inverse_dynamics_epiplexity, latent_dynamics_epiplexity, pixel_act_epiplexity)

torch.manual_seed(0)
base = ["data=tworoom", "model=epi", "loss.reg=epi"]
cfg = train.load_cfg(base)
assert (cfg.loss.epi.target, cfg.loss.epi.detach_inputs, cfg.loss.epi.heldout) == ("frame", False, False), "defaults must stay EpiWM"
assert train.load_cfg(base + ["loss.epi.target=latent"]).loss.epi.target == "latent"
assert train.load_cfg(base + ["loss.epi.target=pixel_act"]).loss.epi.target == "pixel_act"
assert train.load_cfg(base + ["loss.epi.target=latent_inv"]).loss.epi.target == "latent_inv"

# pairing, with ids 10*window + time written into every tensor
B, T, D = 5, 4, 3
ids = (torch.arange(B)[:, None] * 10 + torch.arange(T)[None]).float()
emb, act = ids[..., None].expand(B, T, D), ids[..., None].expand(B, T, 2)
pix = ids[..., None, None, None].expand(B, T, 3, 8, 8)
z, x = train.reg_rows(emb, pix, act, "frame")
assert torch.equal(z, emb.reshape(-1, D)) and torch.equal(x, pix.reshape(-1, 3, 8, 8))
z, x = train.reg_rows(emb, pix, act, "next")
assert torch.equal(x[:, 0, 0, 0], z[:, 0] + 1)
z, a, zn = train.reg_rows(emb, pix, act, "latent")
assert z.shape == (B * (T - 1), D) and torch.equal(a[:, 0], z[:, 0]) and torch.equal(zn[:, 0], z[:, 0] + 1)
assert torch.equal(train.reg_rows(emb, pix, act, "latent_delta")[2], torch.ones(B * (T - 1), D))
z, a, dz = train.reg_rows(emb, pix, act, "latent_skip")  # input frames 1 .. T-2, target = frame after minus frame before
assert z.shape == (B * (T - 2), D) and torch.equal(a[:, 0], z[:, 0]) and (z[:, 0] % 10).tolist() == [1.0, 2.0] * B
assert torch.equal(dz, torch.full((B * (T - 2), D), 2.0))
z, a, dy = train.reg_rows(emb, 3 * ids[..., None].expand(B, T, 4), act, "pixel_act")  # `pixels` = CNN features
assert z.shape == (B * (T - 1), D) and torch.equal(a[:, 0], z[:, 0]) and torch.equal(dy, torch.full((B * (T - 1), 4), 3.0))
zi, zni, ai = train.idm_rows(emb, act)  # inverse dynamics: (z_t, z_{t+1}, a_t), same pairs as the latent targets
assert zi.shape == (B * (T - 1), D) and torch.equal(ai[:, 0], zi[:, 0]) and torch.equal(zni[:, 0], zi[:, 0] + 1)
assert all(torch.equal(u, v) for u, v in zip(train.reg_rows(emb, pix, act, "latent_inv"), (zi, zni, ai))), "latent_inv rows = idm rows"
print("pairing ok")

# warm-up, floor and probes (train.py "Warm-up and floor"): config, head shape, gradient to the latents only when attached
from module import InverseDynamicsHead  # noqa: E402

c0 = train.load_cfg(base)
assert (c0.loss.warmup.frac, c0.loss.epi.sigreg_floor, c0.probe) == (0, 0, ""), "warm-up, floor and probe must be off by default"
ci = train.load_cfg(base + ["loss.epi.target=latent_act", "loss.warmup.reg=sigreg", "loss.warmup.frac=0.1",
                            "loss.epi.sigreg_floor=0.003", "probe=finger_pos"])
assert (ci.loss.warmup.reg, ci.loss.warmup.frac, ci.loss.epi.sigreg_floor) == ("sigreg", 0.1, 0.003)
assert "finger_pos" in ci.data.dataset.keys_to_load and "finger_pos" in ci.data.dataset.keys_to_cache
assert "finger_pos" not in c0.data.dataset.keys_to_load
cpx = train.load_cfg(base + ["loss.epi.target=latent_act", "loss.warmup.reg=pixel_act", "loss.warmup.frac=0.2"])
assert (cpx.loss.warmup.reg, cpx.loss.warmup.frac) == ("pixel_act", 0.2)
probe = torch.nn.Linear(192, 2)
e = torch.randn(4, 4, 192, requires_grad=True)
(probe(e.reshape(-1, 192).detach()) - torch.randn(16, 2)).pow(2).mean().backward()
assert e.grad is None and probe.weight.grad is not None, "the linear probe must not reach the encoder"
e = torch.randn(4, 4, 192, requires_grad=True)
head = InverseDynamicsHead(192, 10, ci.loss.idm.hidden)
e = torch.randn(4, 4, 192, requires_grad=True)
head = InverseDynamicsHead(192, 10, ci.loss.idm.hidden)
zi, zni, ai = train.idm_rows(e, torch.randn(4, 4, 10))
assert head(zi, zni).shape == (12, 10)
(head(zi, zni) - ai).pow(2).mean().backward()
assert e.grad is not None and e.grad.abs().sum() > 0 and head.net.net[0].weight.grad is not None
e.grad = None
(head(zi.detach(), zni.detach()) - ai).pow(2).mean().backward()
assert e.grad is None, "the phase-2 probe must not reach the encoder"
print("idm ok")

# the real model on a tiny random batch
A = cfg.data.dataset.frameskip * 2
cfg.model.action_encoder.input_dim = A
model = hydra.utils.instantiate(cfg.model).train()
cnn = Reservoir(cfg.loss.epi.width, cfg.loss.epi.reservoir_seed).eval()
lat = LatentReservoir(cfg.model.projector.output_dim, A, cfg.loss.epi.width, cfg.loss.epi.reservoir_seed).eval()
chi_train = StateReservoir(cfg.model.projector.output_dim, cfg.loss.epi.chi_width, cfg.loss.epi.reservoir_seed + 1000).eval()
B, T, H, P = 8, cfg.history_size + cfg.num_preds, cfg.history_size, cfg.num_preds
batch = dict(pixels=torch.randn(B, T, 3, cfg.img_size, cfg.img_size), action=torch.randn(B, T, A))
out = model.encode(batch)
emb = out["emb"].float()
l_pred = (model.predict(emb[:, :H], out["act_emb"][:, :H]).float() - emb[:, P:]).pow(2).mean()
for target, detach in (("frame", False), ("next", False), ("latent", False), ("latent", True), ("latent_delta", False),
                       ("latent_skip", False), ("latent_skip", True), ("latent_act", False), ("latent_act", True),
                       ("latent_act_cond", False), ("latent_act_cond", True)):
    ckw = dict(centre_actions=target == "latent_act", chi=chi_train if target == "latent_act_cond" else None)
    rows = train.reg_rows(emb, batch["pixels"], batch["action"], target)
    if target.startswith("latent"):
        s = latent_dynamics_epiplexity(*rows, lat, detach, **ckw)
    else:
        s = (dynamics_epiplexity if target == "next" else epiplexity)(*rows, cnn)
    g = torch.autograd.grad(s, emb, retain_graph=True)[0].abs().sum(-1).mean(0)  # gradient per frame index
    assert torch.isfinite(s) and s > 0 and torch.isfinite(g).all(), target
    want = dict(frame=[1, 1, 1, 1], next=[1, 1, 1, 0], latent=[0 if detach else 1, 1, 1, 1], latent_delta=[1, 1, 1, 1],
                latent_skip=[1, 1, 1, 1],  # skip: frames 0, 1 are subtracted, 2, 3 are targets, 1, 2 are inputs
                latent_act=[1, 1, 1, 1], latent_act_cond=[1, 1, 1, 1])[target]
    assert [int(v > 0) for v in g] == want, (target, detach, g)
    if target.startswith("latent"):
        sh = latent_dynamics_epiplexity(*rows, lat, detach, heldout=True, **ckw)
    else:
        sh = (dynamics_epiplexity if target == "next" else epiplexity)(*rows, cnn, heldout=True)
    gh = torch.autograd.grad(sh, emb, retain_graph=True)[0]
    assert torch.isfinite(sh) and torch.isfinite(gh).all() and gh.abs().sum() > 0, (target, "heldout")
    print(f"target={target:12s} detach_inputs={detach!s:5s} rows={rows[0].shape[0]:3d} S={float(s):7.2f} "
          f"held-out S={float(sh):7.2f} grad reaches frames {want}")

# pixel_act: the CNN's view of the frame change as a fixed target; the gradient reaches the input frames only
with torch.no_grad():
    pf = cnn(batch["pixels"].reshape(-1, *batch["pixels"].shape[2:])).view(B, T, -1)
rows = train.reg_rows(emb, pf, batch["action"], "pixel_act")
assert not rows[2].requires_grad
for ho in (False, True):
    s = pixel_act_epiplexity(*rows, lat, heldout=ho)
    g = torch.autograd.grad(s, emb, retain_graph=True)[0].abs().sum(-1).mean(0)
    assert torch.isfinite(s) and torch.isfinite(g).all() and (ho or s > 0), ("pixel_act", ho, s)
    assert [int(v > 0) for v in g] == [1, 1, 1, 0], ("pixel_act", ho, g)
try:
    pixel_act_epiplexity(rows[0], rows[1], rows[2].clone().requires_grad_(), lat)
    raise RuntimeError("pixel_act must refuse a target that carries gradient")
except AssertionError:
    pass
print(f"target=pixel_act    rows={rows[0].shape[0]:3d} held-out S={float(s):7.2f} grad reaches frames [1, 1, 1, 0]")

# latent_inv: inverse dynamics, the same random MLP on (z_t, z_{t+1}) read out onto the fixed action; the gradient reaches
# every frame (inputs at t = 0..2, z_{t+1} at t = 1..3) through the features only
inv = LatentReservoir(cfg.model.projector.output_dim, cfg.model.projector.output_dim, cfg.loss.epi.width, cfg.loss.epi.reservoir_seed).eval()
rows = train.reg_rows(emb, batch["pixels"], batch["action"], "latent_inv")
assert rows[0].shape == (B * (T - 1), cfg.model.projector.output_dim) and rows[2].shape == (B * (T - 1), A) and not rows[2].requires_grad
for ho in (False, True):
    s_inv = inverse_dynamics_epiplexity(*rows, inv, heldout=ho)
    g = torch.autograd.grad(s_inv, emb, retain_graph=True)[0].abs().sum(-1).mean(0)
    assert torch.isfinite(s_inv) and torch.isfinite(g).all() and (ho or s_inv > 0), ("latent_inv", ho, s_inv)
    assert [int(v > 0) for v in g] == [1, 1, 1, 1], ("latent_inv", ho, g)
    print(f"target=latent_inv   heldout={ho!s:5s} rows={rows[0].shape[0]:3d} S={float(s_inv):7.2f} grad reaches frames [1, 1, 1, 1]")
try:
    inverse_dynamics_epiplexity(rows[0], rows[1], rows[2].clone().requires_grad_(), inv)
    raise RuntimeError("latent_inv must refuse a target that carries gradient")
except AssertionError:
    pass

# deeper latent reservoir (loss.epi.latent_depth=2): same first/last layers as depth 1, score and gradient sane
lat2 = LatentReservoir(cfg.model.projector.output_dim, A, cfg.loss.epi.width, cfg.loss.epi.reservoir_seed, depth=2).eval()
assert torch.equal(lat2.fz.weight, lat.fz.weight) and torch.equal(lat2.out.weight, lat.out.weight) and len(lat2.mid) == 1
s2 = latent_dynamics_epiplexity(*train.reg_rows(emb, batch["pixels"], batch["action"], "latent"), lat2)
g2 = torch.autograd.grad(s2, emb, retain_graph=True)[0]
assert torch.isfinite(s2) and s2 > 0 and torch.isfinite(g2).all() and g2.abs().sum() > 0
print(f"latent reservoir depth=2: S={float(s2):7.2f}")

# held-out scoring at the training row count: noise must earn ~nothing, structure must not
g = torch.Generator().manual_seed(0)
h = torch.randn(384, 192, generator=g)
noise, structure = torch.randn(384, 192, generator=g), h @ torch.linalg.qr(torch.randn(192, 192, generator=g))[0]
s_noise, s_struct = float(heldout_score(noise, h)), float(heldout_score(structure, h))
assert abs(s_noise) < 0.05 * s_struct, (s_noise, s_struct)
print(f"held-out score: noise {s_noise:.1f} vs readable structure {s_struct:.1f}")

# What the targets pay for, at the training sizes (128 windows of 4 frames, 192 dims), held-out scoring, on latents
# whose every dimension mixes the content (random rotation). Content: a 2-d state that moves with the action; a
# static background (constant within a window); per-frame noise; a "mover" that changes on its own, the same way
# whatever the action (a phase advancing 0.5 rad per step).
#   latent        pays most for the static content, and for the mover
#   latent_delta  pays for the noise (its target contains a copy of the input)
#   latent_skip   static content earns exactly 0 and noise ~0, but the mover is paid more than the state
#   latent_act    only what the action changes is paid: static, noise and the mover all earn ~0
# One batch of the held-out score is a noisy estimate (about +-3 bits here), so the comparisons are on the mean of four.
def synthetic(kind, seed, B=128, T=4, D=192, A=10):
    g = torch.Generator().manual_seed(seed)
    act = torch.randn(B, T, A, generator=g)
    pos = torch.cumsum(torch.cat([torch.rand(B, 1, 2, generator=g) * 2 - 1, 0.1 * act[:, :-1, :2]], 1), 1)   # s' = s + 0.1 a
    code = lambda x: torch.tanh(x @ (1.5 * torch.randn(x.shape[-1], D, generator=g)) + torch.randn(D, generator=g))
    state = code(pos)
    static = (torch.randn(B, 1, 16, generator=g) @ torch.randn(16, D, generator=g)).expand(B, T, D)
    noise = torch.randn(B, T, D, generator=g)
    phase = torch.rand(B, 1, generator=g) * 6.2832 + 0.5 * torch.arange(T)
    mover = code(torch.stack([phase.cos(), phase.sin()], -1))
    z = torch.cat(dict(state=[state], static=[static], noise=[noise], mover=[mover],
                       state_static=[state[..., :96], static[..., :96]], state_noise=[state[..., :96], noise[..., :96]],
                       state_mover=[state[..., :96], mover[..., :96]])[kind], -1)
    z = (z - z.mean((0, 1))) / z.std((0, 1)).clamp_min(1e-6)
    return z @ torch.linalg.qr(torch.randn(D, D, generator=g))[0], act   # rotated: every dimension mixes everything

lat10 = LatentReservoir(192, 10, 192, cfg.loss.epi.reservoir_seed).eval()
table = {}
with torch.no_grad():
    for kind in ("state", "state_static", "state_noise", "state_mover", "static", "noise", "mover"):
        table[kind] = {}
        for t in ("latent", "latent_delta", "latent_skip", "latent_act"):
            vals = [latent_dynamics_epiplexity(*train.reg_rows(zk, None, ak, t), lat10, heldout=True, centre_actions=t == "latent_act")
                    for zk, ak in (synthetic(kind, seed) for seed in range(4))]
            table[kind][t] = float(torch.stack(vals).mean())
        print(f"held-out score of {kind:12s} latents: " + "  ".join(f"{t}={v:7.2f}" for t, v in table[kind].items()))
skip = {k: v["latent_skip"] for k, v in table.items()}
assert abs(skip["static"]) < 1e-3 * skip["state"], skip
assert abs(skip["noise"]) < 0.5 * skip["state"] and skip["state_noise"] < skip["state"], skip
assert 0 < skip["state_static"] < skip["state"] < skip["mover"], skip
assert table["state_static"]["latent"] > table["state"]["latent"], "the plain latent target is expected to prefer static content"
assert table["noise"]["latent_delta"] > table["state"]["latent_delta"], "latent_delta is expected to pay for noise"
print("skip-frame target ok")
act = {k: v["latent_act"] for k, v in table.items()}
assert abs(act["static"]) < 1e-3 * act["state"], act
assert max(abs(act["noise"]), abs(act["mover"])) < 0.4 * act["state"], act
assert all(0 < act[k] < act["state"] for k in ("state_static", "state_noise", "state_mover")), act
# latent_inv on the same latents: only a pair (z_t, z_{t+1}) that identifies the action earns anything held-out. Only the
# state moves with the action (2 of its 10 dims), so static content, noise and the mover earn ~0
inv10 = LatentReservoir(192, 192, 192, cfg.loss.epi.reservoir_seed).eval()
inv_tab = {}
with torch.no_grad():
    for kind in ("state", "state_static", "state_noise", "state_mover", "static", "noise", "mover"):
        vals = [inverse_dynamics_epiplexity(*train.reg_rows(zk, None, ak, "latent_inv"), inv10, heldout=True)
                for zk, ak in (synthetic(kind, seed) for seed in range(4))]
        inv_tab[kind] = float(torch.stack(vals).mean())
print("held-out latent_inv score: " + "  ".join(f"{k}={v:.2f}" for k, v in inv_tab.items()))
assert inv_tab["state"] > 0, inv_tab
assert max(abs(inv_tab[k]) for k in ("static", "noise", "mover")) < 0.4 * inv_tab["state"], inv_tab  # measured: 7.4 vs |1.3| at most
# in-sample it pays for high-rank features whatever they encode (noise ~41 bits, state ~29): run it held-out
with torch.no_grad():
    inv_in = {k: float(inverse_dynamics_epiplexity(*train.reg_rows(zk, None, ak, "latent_inv"), inv10))
              for k, (zk, ak) in (("state", synthetic("state", 0)), ("noise", synthetic("noise", 0)))}
assert inv_in["noise"] > inv_in["state"], inv_in
print(f"inverse-dynamics score ok (in-sample: noise {inv_in['noise']:.0f} bits vs state {inv_in['state']:.0f})")
# in-sample, the same score pays for whatever varies: that is why latent_act runs held-out
zk, ak = synthetic("noise", 0)
with torch.no_grad():
    s_in = float(latent_dynamics_epiplexity(*train.reg_rows(zk, None, ak, "latent_act"), lat10, centre_actions=True))
assert s_in > 5 * act["state"], (s_in, act)
# centred features: averaged over the actions of their half of the batch they vanish, row by row
from epiplexity import action_centred  # noqa: E402
zt, at, _ = train.reg_rows(zk, None, ak, "latent_act")
hc, n = action_centred(lat10, zt, at), len(zt) // 2
i = 5; allpairs = lat10(zt[i:i + 1].expand(n, -1), at[:n])
assert torch.allclose(hc[i], lat10(zt[i:i + 1], at[i:i + 1])[0] - allpairs.mean(0), atol=1e-5)
print(f"action-centred score ok (in-sample it would pay {s_in:.0f} bits for noise)")
# state-centred features (epiplexity.state_centred, the policy-robust centring; analysis/centering_sim.py): with a
# near-zero ridge each half's residual is orthogonal to the centred chi(z) features, and under the random actions of
# `synthetic` the score is what action_centred gives (the two centrings agree when actions ignore the state)
from epiplexity import StateReservoir, state_centred  # noqa: E402
chi = StateReservoir(192, 64, 5000).eval()
with torch.no_grad():
    hs = state_centred(lat10, chi, zt, at, lam=1e-8).double()
    for lo, hi in ((0, n), (n, 2 * n)):
        c = chi(zt[lo:hi]).double()
        c = c - c.mean(0)
        assert (c.T @ hs[lo:hi]).abs().max() < 1e-5 * c.norm() * hs[lo:hi].norm()
    s_state = []
    for seed in range(4):
        z_sc, a_sc = synthetic("state", seed)
        zs, as_, ys = train.reg_rows(z_sc, None, a_sc, "latent_act")
        s_state.append(float(heldout_score(ys, state_centred(lat10, chi, zs, as_))))
    s_state = sum(s_state) / len(s_state)
assert abs(s_state - act["state"]) < 0.15 * act["state"], (s_state, act["state"])
print(f"state-centred score ok: {s_state:.2f} vs action-centred {act['state']:.2f} under random actions")
# pixel_act on a fixed target in which an action-driven state AND an action-independent mover both move (the frame
# change as the CNN sees it). The mover alone earns ~0 (centring); a latent blind to the state still earns the
# action's state-averaged effect (l0 > 0, what lets the score pull the state in); a latent with the state earns more.
px = {k: [] for k in ("state", "blind", "mover_only")}
with torch.no_grad():
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)
        ak = torch.randn(128, 4, 10, generator=g)
        pos = torch.cumsum(torch.cat([torch.rand(128, 1, 2, generator=g) * 2 - 1, 0.1 * ak[:, :-1, :2]], 1), 1)
        phase = torch.rand(128, 1, generator=g) * 6.2832 + 0.5 * torch.arange(4)
        mov = torch.stack([phase.cos(), phase.sin()], -1)
        code = lambda x, d: torch.tanh(x @ (1.5 * torch.randn(x.shape[-1], d, generator=g)) + torch.randn(d, generator=g))
        zs, zm, ys, ym = code(pos, 96), code(mov, 96), code(pos, 192), code(mov, 192)
        rot = torch.linalg.qr(torch.randn(192, 192, generator=g))[0]
        z_state = torch.cat([zs, zm], -1) @ rot
        z_blind = torch.cat([torch.randn(128, 1, 96, generator=g).expand(128, 4, 96), zm], -1) @ rot
        S = lambda zk, y: float(pixel_act_epiplexity(*train.reg_rows(zk, y, ak, "pixel_act"), lat10, heldout=True))
        px["state"].append(S(z_state, ys + ym)); px["blind"].append(S(z_blind, ys + ym)); px["mover_only"].append(S(z_state, ym))
px = {k: sum(v) / len(v) for k, v in px.items()}
print("pixel_act held-out score: " + "  ".join(f"{k}={v:.2f}" for k, v in px.items()))
assert px["state"] > px["blind"] > 0.2 * px["state"], px
assert abs(px["mover_only"]) < 0.3 * px["state"], px
(l_pred - cfg.loss.epi.weight * s / float(s.detach())).backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
# noise distractor: one independent patch per frame, nothing else touched, same call in train and eval layouts
from distractor import NoisePatch  # noqa: E402

clean = torch.zeros(4, 3, 224, 224)
noisy = NoisePatch(28)(clean)
changed = (noisy != clean).any(1)  # [frame, H, W]
assert changed[:, :28, 196:].all() and not changed[:, 28:, :].any() and not changed[:, :, :196].any()
assert clean.abs().sum() == 0, "input must not be modified in place"
assert not torch.equal(noisy[0], noisy[1]), "each frame needs its own pattern"
assert NoisePatch(28)(torch.zeros(3, 224, 224)).shape == (3, 224, 224) and NoisePatch(28)(torch.zeros(2, 4, 3, 224, 224)).shape == (2, 4, 3, 224, 224)
assert train.load_cfg(base + ["distractor=28"]).distractor == 28 and train.load_cfg(base).distractor == 0
# scatter layout on a white frame with a red "agent": 12 cells per frame, different per frame, none near the agent
mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
frame = torch.ones(3, 224, 224)
frame[1:, 100:114, 60:74] = 0.0                                   # a pure-red square: cell row 7, column 4
clean = ((frame - mean) / std).expand(6, 3, 224, 224)
noisy = NoisePatch(train.load_cfg(base + ["distractor=s12"]).distractor)(clean)
cells = (noisy != clean).any(1).view(6, 16, 14, 16, 14).any(4).any(2)   # [frame, cell row, cell column]
assert (cells.sum((1, 2)) <= 12).all() and (cells.sum((1, 2)) >= 10).all(), cells.sum((1, 2))  # a grey equal to white is invisible
assert not cells[:, 6:9, 3:6].any(), "cells on or next to the agent must stay clean"
assert not torch.equal(cells[0], cells[1]), "each frame needs its own cells"
print("noise distractor ok")
# static background: one crop per episode, the same in every frame, the agent kept; identical in the training
# layout (a [T, 3, H, W] sample) and the evaluation layout ([envs, 1, H, W, 3]). Synthetic texture: no assets needed.
import tempfile  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from distractor import EpisodeWood, WoodFrames, is_wood  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    Image.fromarray(np.random.default_rng(0).integers(0, 200, (300, 400, 3), dtype=np.uint8)).save(f"{d}/wood_texture.png")
    wood = EpisodeWood("wood", seed=0, assets=d)
    frames = torch.full((4, 3, 224, 224), 255, dtype=torch.uint8)   # a white room ...
    frames[:, :, 100:120, 100:120] = 7                              # ... with a dark agent
    a, b = wood(frames, 3), wood(frames, 4)
    assert a.dtype == torch.uint8 and a.shape == frames.shape and (frames[:, :, 0, 0] == 255).all(), "input must not be modified"
    assert torch.equal(a[:, :, 100:120, 100:120], frames[:, :, 100:120, 100:120]), "the agent must be kept"
    assert (a[:, :, :100] != 255).any(), "the background must be replaced"
    assert torch.equal(a[0], a[3]) and not torch.equal(a[0], b[0]), "one crop per episode, another for another episode"
    sample = WoodFrames(wood, "ep_idx")({"pixels": frames.clone(), "ep_idx": torch.tensor([3, 3, 3, 3])})
    assert torch.equal(sample["pixels"], a)
    env = wood(frames.permute(0, 2, 3, 1).numpy()[:2, None], [3, 4])
    assert (env[0, 0] == a[0].permute(1, 2, 0).numpy()).all() and (env[1, 0] == b[0].permute(1, 2, 0).numpy()).all()
assert is_wood(train.load_cfg(base + ["distractor=woodcube"]).distractor) and not is_wood(train.load_cfg(base + ["distractor=s12"]).distractor)
print("static background ok")
# stale noise (training augmentation): on a noised frame everything that stayed put is replaced by per-cell grey,
# the mover is kept where it is on that frame, and nothing shows where it was on the other frames
from distractor import StaleNoise  # noqa: E402

rng = np.random.default_rng(0)
window = np.repeat(rng.integers(0, 256, (1, 224, 224, 3), dtype=np.uint8), 4, 0)   # a static textured background ...
agent = rng.integers(0, 256, (4, 20, 20, 3), dtype=np.uint8)
for t in range(4):                                                                 # ... and a textured 20-px mover, 10 px per frame
    window[t, 100:120, 40 + 10 * t:60 + 10 * t] = agent[t]
torch.manual_seed(0)
out = StaleNoise(1.0)({"pixels": window.copy()})["pixels"]
assert out.dtype == np.uint8 and out.shape == window.shape
for t in range(4):
    keep = np.zeros((224, 224), bool); keep[100:120, 40 + 10 * t:60 + 10 * t] = True
    same = (out[t] == window[t]).all(-1)
    assert same[keep].mean() > 0.97, "the mover must be kept"   # a random pixel can agree with another frame by chance
    assert same[~keep].mean() < 0.02, "everything static must be replaced, including where the mover was or will be"
    cells = out[t].reshape(16, 14, 16, 14, 3)[:5]              # rows of cells far from the mover: one grey level per cell
    assert (cells == cells[:, :1, :, :1, :1]).all(), "noise is one grey level per 14-px cell"
assert not np.array_equal(out[0, :56], out[1, :56]), "each frame needs its own noise"
assert np.array_equal(StaleNoise(1.0, cells=1e-9)({"pixels": window.copy()})["pixels"], window), "no cell chosen: no change"
hidden = np.array([[(StaleNoise(0.5)({"pixels": window.copy()})["pixels"][t, :56] != window[t, :56]).any((1, 2)).mean() for t in range(4)]
                   for _ in range(50)])
assert set(np.unique(hidden > 0.5)) == {False, True} and ((hidden < 0.02) | (hidden > 0.98)).all(), "whole frames: noised or clean"
assert 0.35 < (hidden > 0.5).mean() < 0.65, hidden.mean()
part = (StaleNoise(1.0, cells=0.5)({"pixels": window.copy()})["pixels"][:, :56] != window[:, :56]).any(-1).mean()
assert 0.4 < part < 0.6, part
chw = torch.from_numpy(window).permute(0, 3, 1, 2).contiguous()
out_t = StaleNoise(1.0)({"pixels": chw.clone()})["pixels"]                       # the layout train.py feeds it
assert torch.is_tensor(out_t) and out_t.dtype == torch.uint8 and out_t.shape == chw.shape
assert (out_t[0, :, 100:120, 40:60] == chw[0, :, 100:120, 40:60]).float().mean() > 0.97 and not torch.equal(out_t[:, :, :56], chw[:, :, :56])
c2 = train.load_cfg(base + ["stale_noise=0.5"])
assert (c2.stale_noise, c2.stale_cells) == (0.5, 1.0) and train.load_cfg(base).stale_noise == 0
print("stale noise ok")
# moving distractors (CF-JEPA's sliding rectangles): 49 px deep from an edge, 18-36 px wide, constant speed of
# 3-18 px per step along the edge with wrap-around, one set per episode, placed by (episode, step) alone
from distractor import EdgeRects, RectFrames, is_rect  # noqa: E402

one, two = EdgeRects("rect1", seed=7), EdgeRects("rect2", seed=7)
white = np.full((1, 224, 224, 3), 255, np.uint8)
for ep in range(40):
    (edge, width, start, vel, *colour), = one.rects(ep)
    assert edge in (0, 1, 2, 3) and 18 <= width <= 36 and 3 <= abs(vel) <= 18 and 0 <= start < 224
    assert colour[1] >= 140 and colour[0] <= colour[1] - 40 and colour[2] <= colour[1] + 10, colour   # green to teal
    for step in (0, 13):
        changed = (one(white, ep, step)[0] != 255).any(-1)
        assert changed.sum() == 49 * int(width), (ep, step, changed.sum())            # also while it wraps around
        band = [changed[:49], changed[-49:], changed[:, :49], changed[:, -49:]][int(edge)]
        assert band.sum() == changed.sum(), "a rectangle stays within 49 px of its edge"
    cols = lambda step: np.nonzero((one(white, ep, step)[0] != 255).any(-1).any(0 if edge < 2 else 1))[0]
    if len(cols(0)) == width and len(cols(1)) == width and cols(0).max() - cols(0).min() == width - 1 and cols(1).max() - cols(1).min() == width - 1:
        assert abs((cols(1).min() - cols(0).min()) - vel) <= 1, "one step moves it by its velocity"
assert np.array_equal(one.rects(3), EdgeRects("rect1", seed=7).rects(3)) and not np.array_equal(one.rects(3), one.rects(4))
assert not np.array_equal(one.rects(3), EdgeRects("rect1", seed=8).rects(3)) and len(two.rects(0)) == 2
assert np.array_equal(EdgeRects("rect1s5", seed=7)(white, 3, 5), one(white, 3, 1)), "rect<N>s5: the speed is per 5 frames"
(edge, width, start, vel, *colour), = one.rects(0)     # the agent stays on top; walls and background are covered
scene = white[0].copy()
yy, xx = np.mgrid[:224, :224]
blob = np.exp(-(((xx - 20) ** 2 + (yy - 20) ** 2) / (2 * 6.0 ** 2)))                  # TwoRoom's agent: red blended into white
scene[..., 1:] = np.rint(255 * (1 - blob))[..., None].astype(np.uint8)
scene[100:110] = 0; scene[:, 100:110] = 0                                             # walls
full = np.zeros((224, 224), bool)
for step in range(0, 224, 3):                                                         # sweep the rectangle along its whole edge
    out = one(scene[None], 0, step)[0]
    inside = (out != scene).any(-1); full |= inside
    assert np.array_equal(out[20, 20], [255, 0, 0]), "the agent's centre must stay red"
    wall = inside & (scene == 0).all(-1)
    assert (out[wall] == np.array(colour, np.uint8)).all(), "walls are covered"
    assert (out[inside & (scene == 255).all(-1)] == np.array(colour, np.uint8)).all()
assert full.sum() > 0.9 * 49 * 224
chw = torch.from_numpy(np.repeat(white, 4, 0)).permute(0, 3, 1, 2).contiguous()
sample = RectFrames(two, "ep_idx")({"pixels": chw.clone(), "ep_idx": torch.full((4, 1), 9), "step_idx": torch.tensor([[40], [45], [50], [55]])})
assert torch.is_tensor(sample["pixels"]) and sample["pixels"].shape == chw.shape and sample["pixels"].dtype == torch.uint8
for j, step in enumerate((40, 45, 50, 55)):   # each frame of a window shows the rectangles at its own step
    assert np.array_equal(sample["pixels"][j].permute(1, 2, 0).numpy(), two(white, 9, step)[0])
c3 = train.load_cfg(base + ["distractor=rect2"])
assert is_rect(c3.distractor) and not is_wood(c3.distractor) and not is_rect("s12") and not is_rect("wood")
# Reacher's rule for what stays in front: the floor is blue, the arm is not
from distractor import rect_env  # noqa: E402

assert [rect_env(n) for n in ("tworoom.h5", "/scratch/tworoom_runs/datasets/reacher.h5", "swm/TwoRoom-v1", "swm/ReacherDMControl-v0")] \
    == ["tworoom", "reacher", "tworoom", "reacher"]
warm = EdgeRects("rect1", seed=7, env="reacher")
floor = np.tile(np.array([40, 80, 115], np.uint8), (224, 224, 1))
arm = floor.copy()
arm[:, 20:24] = arm[20:24] = arm[:, 200:204] = arm[200:204] = [250, 200, 90]         # yellow lines through all four edge bands
seen = np.zeros((224, 224), bool)
for step in range(0, 224, 3):
    out = warm(arm[None], 0, step)[0]
    changed = (out != arm).any(-1); seen |= changed
    assert changed.sum() >= 49 * 18 - 8 * 49 and (arm[changed] == floor[0, 0]).all(), "only floor pixels are covered: the arm stays in front"
assert seen.sum() > 0.8 * 49 * 224
# Cube's rule: whatever is not the static background (woodcube's mask) stays in front; Push-T's: whatever is not white
assert [rect_env(n) for n in ("ogbench/cube_single_expert.h5", "swm/OGBCube-v0", "pusht_expert_train.h5", "swm/PushT-v1")] \
    == ["cube", "cube", "pusht", "pusht"]
with tempfile.TemporaryDirectory() as d:
    table = np.tile(np.array([120, 110, 90], np.int16), (224, 224, 1))
    table[:4, :4] = -1                                                                # undefined: never covered
    np.save(f"{d}/cube_static_background.npy", table)
    static = EdgeRects("rect1", seed=7, env="cube", assets=d)
    frame = table.clip(0, 255).astype(np.uint8)
    frame[:4, :4] = table[4, 4]
    frame[:, 20:24] = frame[20:24] = frame[:, 200:204] = frame[200:204] = [200, 40, 40]   # the arm through all four bands
    frame[190:194] = np.clip(table[190:194] + 6, 0, 255)                             # within tolerance: still background (bottom band)
    seen = np.zeros((224, 224), bool)
    for step in range(0, 224, 3):
        out = static(frame[None], 0, step)[0]
        changed = (out != frame).any(-1); seen |= changed
        assert not changed[:4, :4].any() and not (changed & (frame == [200, 40, 40]).all(-1)).any(), "the arm stays in front"
    assert seen.sum() > 0.8 * 49 * 224 and seen[190:194].all()
pt = white[0].copy(); pt[30:40, :] = [60, 60, 200]                                    # Push-T: a blue bar across the top band
out = EdgeRects("rect1", seed=1, env="pusht")(np.stack([pt] * 40), np.arange(40), 0)
assert (out != pt).any() and (out[:, 30:40] == [60, 60, 200]).all(), "Push-T: everything not white stays in front"
print("moving distractors ok")

# the throughput changes: GPU image pipeline, action_centred fast path, strided h5 read (test_gpu_aug.py)
import test_gpu_aug  # noqa: E402

for t in (test_gpu_aug.test_rects, test_gpu_aug.test_preprocess, test_gpu_aug.test_pipeline,
          test_gpu_aug.test_action_centred, test_gpu_aug.test_strided_h5):
    t()
c4 = train.load_cfg(base + ["gpu_aug=false", "strided_read=false"])
assert c4.gpu_aug is False and c4.strided_read is False and train.load_cfg(base).gpu_aug is True
print("gpu_aug ok")
print(f"smoke test passed | torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
