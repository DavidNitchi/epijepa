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
from epiplexity import (LatentReservoir, Reservoir, dynamics_epiplexity, epiplexity,  # noqa: E402
                        heldout_score, latent_dynamics_epiplexity)

torch.manual_seed(0)
base = ["data=tworoom", "model=epi", "loss.reg=epi"]
cfg = train.load_cfg(base)
assert (cfg.loss.epi.target, cfg.loss.epi.detach_inputs, cfg.loss.epi.heldout) == ("frame", False, False), "defaults must stay EpiWM"
assert train.load_cfg(base + ["loss.epi.target=latent"]).loss.epi.target == "latent"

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
print("pairing ok")

# the real model on a tiny random batch
A = cfg.data.dataset.frameskip * 2
cfg.model.action_encoder.input_dim = A
model = hydra.utils.instantiate(cfg.model).train()
cnn = Reservoir(cfg.loss.epi.width, cfg.loss.epi.reservoir_seed).eval()
lat = LatentReservoir(cfg.model.projector.output_dim, A, cfg.loss.epi.width, cfg.loss.epi.reservoir_seed).eval()
B, T, H, P = 8, cfg.history_size + cfg.num_preds, cfg.history_size, cfg.num_preds
batch = dict(pixels=torch.randn(B, T, 3, cfg.img_size, cfg.img_size), action=torch.randn(B, T, A))
out = model.encode(batch)
emb = out["emb"].float()
l_pred = (model.predict(emb[:, :H], out["act_emb"][:, :H]).float() - emb[:, P:]).pow(2).mean()
for target, detach in (("frame", False), ("next", False), ("latent", False), ("latent", True), ("latent_delta", False),
                       ("latent_skip", False), ("latent_skip", True)):
    rows = train.reg_rows(emb, batch["pixels"], batch["action"], target)
    if target.startswith("latent"):
        s = latent_dynamics_epiplexity(*rows, lat, detach)
    else:
        s = (dynamics_epiplexity if target == "next" else epiplexity)(*rows, cnn)
    g = torch.autograd.grad(s, emb, retain_graph=True)[0].abs().sum(-1).mean(0)  # gradient per frame index
    assert torch.isfinite(s) and s > 0 and torch.isfinite(g).all(), target
    want = dict(frame=[1, 1, 1, 1], next=[1, 1, 1, 0], latent=[0 if detach else 1, 1, 1, 1], latent_delta=[1, 1, 1, 1],
                latent_skip=[1, 1, 1, 1])[target]  # skip: frames 0, 1 are subtracted, 2, 3 are targets, 1, 2 are inputs
    assert [int(v > 0) for v in g] == want, (target, detach, g)
    if target.startswith("latent"):
        sh = latent_dynamics_epiplexity(*rows, lat, detach, heldout=True)
    else:
        sh = (dynamics_epiplexity if target == "next" else epiplexity)(*rows, cnn, heldout=True)
    gh = torch.autograd.grad(sh, emb, retain_graph=True)[0]
    assert torch.isfinite(sh) and torch.isfinite(gh).all() and gh.abs().sum() > 0, (target, "heldout")
    print(f"target={target:12s} detach_inputs={detach!s:5s} rows={rows[0].shape[0]:3d} S={float(s):7.2f} "
          f"held-out S={float(sh):7.2f} grad reaches frames {want}")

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

# what the skip-frame target is for, at the training sizes (128 windows of 4 frames, 192 dims): content that is
# constant within a window earns exactly nothing however it is mixed into the dimensions, and per-frame noise earns
# ~nothing under held-out scoring, while a state that moves with the action is paid. target=latent pays most for
# the static content, target=latent_delta for the noise. One batch of the held-out score is a noisy estimate
# (about +-3 bits here), so the comparisons are on the mean of four.
def synthetic(kind, seed, B=128, T=4, D=192, A=10):
    g = torch.Generator().manual_seed(seed)
    act = torch.randn(B, T, A, generator=g)
    pos = torch.cumsum(torch.cat([torch.rand(B, 1, 2, generator=g) * 2 - 1, 0.1 * act[:, :-1, :2]], 1), 1)   # s' = s + 0.1 a
    state = torch.tanh(pos @ (1.5 * torch.randn(2, D, generator=g)) + torch.randn(D, generator=g))
    static = (torch.randn(B, 1, 16, generator=g) @ torch.randn(16, D, generator=g)).expand(B, T, D)
    noise = torch.randn(B, T, D, generator=g)
    z = torch.cat(dict(state=[state], static=[static], noise=[noise], state_static=[state[..., :96], static[..., :96]],
                       state_noise=[state[..., :96], noise[..., :96]])[kind], -1)
    z = (z - z.mean((0, 1))) / z.std((0, 1)).clamp_min(1e-6)
    return z @ torch.linalg.qr(torch.randn(D, D, generator=g))[0], act   # rotated: every dimension mixes everything

lat10 = LatentReservoir(192, 10, 192, cfg.loss.epi.reservoir_seed).eval()
table = {}
with torch.no_grad():
    for kind in ("state", "state_static", "static", "state_noise", "noise"):
        table[kind] = {}
        for t in ("latent", "latent_delta", "latent_skip"):
            vals = [latent_dynamics_epiplexity(*train.reg_rows(zk, None, ak, t), lat10, heldout=True)
                    for zk, ak in (synthetic(kind, seed) for seed in range(4))]
            table[kind][t] = float(torch.stack(vals).mean())
        print(f"held-out score of {kind:12s} latents: " + "  ".join(f"{t}={v:7.2f}" for t, v in table[kind].items()))
skip = {k: v["latent_skip"] for k, v in table.items()}
assert abs(skip["static"]) < 1e-3 * skip["state"], skip
assert abs(skip["noise"]) < 0.5 * skip["state"] and skip["state_noise"] < skip["state"], skip
assert 0 < skip["state_static"] < skip["state"], skip
assert table["state_static"]["latent"] > table["state"]["latent"], "the plain latent target is expected to prefer static content"
assert table["noise"]["latent_delta"] > table["state"]["latent_delta"], "latent_delta is expected to pay for noise"
print("skip-frame target ok")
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
print(f"smoke test passed | torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
