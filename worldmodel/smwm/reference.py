"""Reference outputs of an SMWM run, computed by SMWM's own loader in SMWM's own environment.

  source $SMWM_DIR/.venv/bin/activate
  python worldmodel/smwm/reference.py <smwm_run_dir>

<smwm_run_dir> holds config.yaml and either weights.pt (a released checkpoint) or checkpoints/last.ckpt (a run of
train.py). Writes, next to them:

  weights.pt     if only the Lightning checkpoint is there: its model weights, as SMWM's eval.py extracts them.
                 Refused if training did not reach the last epoch (last.ckpt exists from the first epoch on).
  reference.pt   a few fixed uint8 frames and actions, with the embeddings and the one-step predictions SMWM's
                 model gives for them. smwm/import_ckpt.py checks the imported model against these, which is what
                 shows that the other library versions on this repo's side (transformers renames the ViT's
                 parameters) left the model unchanged.
"""
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from adapter import METHODS, smwm_dir

run_dir = Path(sys.argv[1]).expanduser().resolve()
cfg = OmegaConf.load(run_dir / "config.yaml")
assert cfg.get("method", "smwm") in METHODS, f"method {cfg.get('method')!r} is not supported; supported: {METHODS}"

if not (run_dir / "weights.pt").is_file():
    ckpt = torch.load(run_dir / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    done, planned = int(ckpt["epoch"]) + 1, int(cfg.trainer.max_epochs)
    assert done >= planned or "--allow-partial" in sys.argv, \
        f"{run_dir.name}: checkpoint is from epoch {done} of {planned}; training did not finish (--allow-partial to export anyway)"
    torch.save({k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}, run_dir / "weights.pt")
    print(f"wrote {run_dir / 'weights.pt'} (epoch {done} of {planned})")

sys.path.insert(0, str(smwm_dir() / "planning"))
from eval import load_jepa_from_run  # noqa: E402  (SMWM's)

model, _ = load_jepa_from_run(run_dir, device="cpu")
g = torch.Generator().manual_seed(0)
pixels = torch.randint(0, 256, (4, 2, 3, int(cfg.img_size), int(cfg.img_size)), generator=g, dtype=torch.uint8)
action = torch.randn(4, 2, int(cfg.data.dataset.frameskip) * int(cfg.wm.action_dim), generator=g)
with torch.no_grad():
    out = model.encode({"pixels": pixels, "action": action})
    pred = model.predict(out["emb"][:, :1], out["act_emb"][:, :1])
torch.save({"pixels": pixels, "action": action, "emb": out["emb"], "pred": pred}, run_dir / "reference.pt")
print(f"wrote {run_dir / 'reference.pt'}")
