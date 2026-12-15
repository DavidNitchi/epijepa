"""CPU smoke test for the SMWM adapter: no dataset, no GPU, no checkpoint, under a minute. Needs the SMWM clone.

  cd worldmodel && python smwm/smoke_test.py          (this repo's venv)

Builds SMWM's model with random weights through the adapter and checks what eval.py and the analysis scripts rely on:
importing SMWM leaves this repo's modules in place; a checkpoint written by save_pretrained loads back through
load_pretrained; `encode` on this repo's normalised frames equals an untouched SMWM model on the raw frames; and
the CEM solver of this repo's stable-worldmodel runs on `get_cost`, which gives the same cost when called again on
the same info dict (the solver reuses it across iterations).
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from gymnasium.spaces import Box
from omegaconf import OmegaConf

WM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WM))
from smwm.adapter import SMWMAdapter, load_planning  # noqa: E402

torch.manual_seed(0)
A, SKIP = 5, 5   # Cube: action dimension, frameskip
CFG = dict(method="smwm", encoder_scale="tiny", patch_size=14, img_size=224, wm=dict(history_size=1, embed_dim=192, action_dim=A),
           predictor=dict(depth=2, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
           inverse=dict(hidden_dim=256), data=dict(dataset=dict(frameskip=SKIP)))

# 1. importing SMWM does not change what this repo's module names resolve to
path = list(sys.path)
planning = load_planning()
import module  # noqa: E402  (this repo's, as hydra imports it for module.ProjectorBN)
assert Path(module.__file__).parent == WM and hasattr(module, "ProjectorBN"), module.__file__
assert sys.path == path and "jepa" not in sys.modules and hasattr(sys.modules["_smwm_module"], "InverseModel")
print("imports: this repo's `module` is untouched, SMWM's is kept as _smwm_module")

# 2. save_pretrained -> load_pretrained, the way eval.py and cube_probe.py load a run
adapter = SMWMAdapter(CFG).eval()
with tempfile.TemporaryDirectory() as tmp:
    config = OmegaConf.create({"_target_": "smwm.adapter.SMWMAdapter", "_recursive_": False, "cfg": CFG})
    swm.wm.utils.save_pretrained(adapter, "smwm_smoke", config=config, filename="weights.pt", cache_dir=tmp)
    model = swm.wm.utils.load_pretrained("smwm_smoke/weights.pt", cache_dir=tmp).eval().requires_grad_(False)
model.interpolate_pos_encoding = True   # eval.py sets it on every model
assert not hasattr(model, "get_action"), "the solver would use the model as a warm-start policy"
print("checkpoint: config.json + weights.pt load back through load_pretrained")

# 3. encode: this repo's ImageNet-normalised frames through the adapter == raw uint8 frames through SMWM's own model
raw = planning.build_jepa(OmegaConf.create(CFG)).eval()
raw.load_state_dict(adapter.model.state_dict())
stats = spt.data.dataset_stats.ImageNet
mean, std = (torch.tensor(stats[k]).view(1, 1, 3, 1, 1) for k in ("mean", "std"))
u8 = torch.randint(0, 256, (3, 2, 3, 224, 224), dtype=torch.uint8)
x = (u8.float() / 255 - mean) / std
with torch.no_grad():
    z, z_raw = model.encode({"pixels": x})["emb"], raw.encode({"pixels": u8})["emb"]
assert z.shape == (3, 2, 192), z.shape
assert torch.allclose(z, z_raw, atol=1e-5), (z - z_raw).abs().max()
assert (z[0] - z[1]).abs().max() > 1e-3, "embeddings do not depend on the frame"
try:
    model.encode({"pixels": u8})
    raise SystemExit("uint8 frames were accepted: they would be encoded without normalisation")
except AssertionError:
    pass
print(f"encode: {tuple(z.shape)}, equal to SMWM's own model on the raw frames (largest difference {(z - z_raw).abs().max():.1e})")

# 4. the planner: get_cost on the solver's shapes, twice on the same dict, then a small CEM run
S, H = 6, 5
info = {"pixels": x[:1, :1, None].expand(1, S, 1, 3, 224, 224), "goal": x[1:2, :1, None].expand(1, S, 1, 3, 224, 224),
        "action": torch.full((1, S, 1, A), float("nan")), "goal_step_idx": torch.zeros(1, S, 1, dtype=torch.long)}
candidates = torch.randn(1, S, H, A * SKIP)
with torch.inference_mode():
    first = model.get_cost(info, candidates)
    again = model.get_cost(info, candidates)
assert first.shape == (1, S) and torch.isfinite(first).all(), first
assert torch.allclose(first, again), "get_cost changes when called again on the same info dict"
assert first.std() > 0, "the cost does not depend on the actions"

solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=8, n_steps=3, topk=2, device="cpu", seed=0)
solver.configure(action_space=Box(-1, 1, (2, A), np.float32), n_envs=2,
                 config=swm.PlanConfig(horizon=H, receding_horizon=H, action_block=SKIP))
out = solver.solve({"pixels": x[:2, :1], "goal": x[1:, :1], "action": torch.full((2, 1, A), float("nan"))})
assert out["actions"].shape == (2, H, A * SKIP) and torch.isfinite(out["actions"]).all(), out["actions"].shape
print(f"planner: get_cost {tuple(first.shape)}, stable across repeated calls; CEM returns actions {tuple(out['actions'].shape)}")
print("smwm smoke test passed")
