"""Import an SMWM run as a checkpoint of this repo: $STABLEWM_HOME/checkpoints/<name>/{config.json, weights.pt}.

  cd worldmodel
  python smwm/import_ckpt.py <smwm_run_dir> --name smwm_cube_s0

<smwm_run_dir> holds config.yaml and weights.pt: a released checkpoint (HF petr-ivashkov/smwm, <env>/<method>/seed<k>)
or a run of train.py after smwm/reference.py. Afterwards the run is evaluated and probed like any other:

  sbatch --export=ALL,ENV_NAME=cube,RUN_NAME=smwm_cube_s0,CKPT_FILE=weights.pt scripts/eval_epiwm_rorqual.sh
  sbatch --export=ALL,RUN=smwm_cube_s0 scripts/cube_probe_rorqual.sh

What it does:
  config   keeps what SMWM's build_jepa reads and what says where the run came from, with every interpolation
           resolved (SMWM saves ${oc.env:...} entries that hydra could not resolve when the checkpoint is loaded).
  weights  SMWM pins a transformers version with the old ViT parameter names; if this environment's ViT names them
           differently they are renamed (convert_hf4_ckpt.rename_keys), and the load is strict either way.
  check    if smwm/reference.py left a reference.pt in the run, the imported checkpoint is loaded back with
           load_pretrained and must reproduce SMWM's own embeddings and predictions on the reference inputs.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # worldmodel/
from convert_hf4_ckpt import rename_keys  # noqa: E402
from smwm.adapter import SMWMAdapter, smwm_dir  # noqa: E402

MODEL_KEYS = ("encoder_scale", "patch_size", "img_size", "wm", "predictor", "inverse")           # read by build_jepa
RECORD_KEYS = ("env", "method", "seed", "subdir", "loss", "distractor", "stale_noise", "stale_cells")  # provenance
TOL = 1e-3   # embeddings are O(1); the same weights under another torch / transformers agree to ~1e-5


def model_config(run_dir):
    raw = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml"), resolve=False)
    raw["data"]["dataset"].pop("cache_dir", None)   # ${oc.env:EXTERNAL_DATA_ROOT,...}: a path on the training machine
    full = OmegaConf.to_container(OmegaConf.create(raw), resolve=True)
    out = {k: full[k] for k in MODEL_KEYS + RECORD_KEYS if k in full}
    out["data"] = {"dataset": {k: full["data"]["dataset"][k] for k in ("frameskip", "num_steps", "name")}}
    out["trainer"] = {"max_epochs": full["trainer"]["max_epochs"]}
    commit = subprocess.run(["git", "-C", str(smwm_dir()), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {**out, "smwm_commit": commit or "unknown", "source": str(run_dir)}


def check(model, ref):
    stats = spt.data.dataset_stats.ImageNet
    mean, std = (torch.tensor(stats[k]).view(1, 1, 3, 1, 1) for k in ("mean", "std"))
    with torch.no_grad():
        out = model.encode({"pixels": (ref["pixels"].float() / 255 - mean) / std, "action": ref["action"]})
        pred = model.predict(out["emb"][:, :1], out["act_emb"][:, :1])
    d_emb, d_pred = (out["emb"] - ref["emb"]).abs().max().item(), (pred - ref["pred"]).abs().max().item()
    print(f"parity with SMWM's own loader: largest difference {d_emb:.2e} (embeddings), {d_pred:.2e} (predictions); tolerance {TOL}")
    assert d_emb < TOL and d_pred < TOL, "the imported model does not reproduce SMWM's outputs"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--name", required=True, help="run name under $STABLEWM_HOME/checkpoints")
    args = ap.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    assert (run_dir / "weights.pt").is_file(), f"{run_dir}/weights.pt missing: for a run of train.py, run smwm/reference.py on it first (SMWM's venv)"

    cfg = model_config(run_dir)
    adapter = SMWMAdapter(cfg).eval()
    state = torch.load(run_dir / "weights.pt", map_location="cpu", weights_only=True)
    if set(state) != set(adapter.model.state_dict()):
        state = rename_keys(state)
        print("renamed the ViT parameters to this environment's transformers layout")
    adapter.model.load_state_dict(state, strict=True)

    config = OmegaConf.create({"_target_": "smwm.adapter.SMWMAdapter", "_recursive_": False, "cfg": cfg})
    swm.wm.utils.save_pretrained(adapter, args.name, config=config, filename="weights.pt")
    model = swm.wm.utils.load_pretrained(f"{args.name}/weights.pt").eval()   # the path eval.py and cube_probe.py take
    if (run_dir / "reference.pt").is_file():
        check(model, torch.load(run_dir / "reference.pt", map_location="cpu", weights_only=True))
    else:
        print(f"no reference.pt in {run_dir}: parity with SMWM's own loader NOT checked (run smwm/reference.py in SMWM's venv, then import again)")
    print(f"imported {run_dir} as {args.name} ({cfg.get('env')}, {cfg.get('method')}, seed {cfg.get('seed')})")


if __name__ == "__main__":
    main()
