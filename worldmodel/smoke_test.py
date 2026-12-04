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
for target, detach in (("frame", False), ("next", False), ("latent", False), ("latent", True), ("latent_delta", False)):
    rows = train.reg_rows(emb, batch["pixels"], batch["action"], target)
    if target.startswith("latent"):
        s = latent_dynamics_epiplexity(*rows, lat, detach)
    else:
        s = (dynamics_epiplexity if target == "next" else epiplexity)(*rows, cnn)
    g = torch.autograd.grad(s, emb, retain_graph=True)[0].abs().sum(-1).mean(0)  # gradient per frame index
    assert torch.isfinite(s) and s > 0 and torch.isfinite(g).all(), target
    want = dict(frame=[1, 1, 1, 1], next=[1, 1, 1, 0], latent=[0 if detach else 1, 1, 1, 1], latent_delta=[1, 1, 1, 1])[target]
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
print(f"smoke test passed | torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
