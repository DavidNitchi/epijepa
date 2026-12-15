"""An SMWM model behind the interface this repo's planner and analysis scripts call.

swm.wm.utils.load_pretrained builds whatever a checkpoint's config.json names and loads weights.pt into it. For an
imported SMWM run (import_ckpt.py) that is SMWMAdapter: it holds SMWM's own JEPA, built by SMWM's own build_jepa
from the run's config, and passes `encode` (analysis/cube_probe.py, latent_map.py) and `get_cost` (the CEM planner
of eval.py) straight through. No SMWM code is copied or changed.

The one difference bridged here: SMWM normalises pixels inside the model (JEPA._preprocess_pixels: /255 for uint8,
then ImageNet mean and std from two buffers), whereas this repo normalises them before the model (eval.py's
img_transform, where the noise patch is also drawn on the normalised image). The adapter sets those two buffers to
0 and 1, so the frames this repo hands over are used as they are and the encoder sees the same numbers as in
SMWM's own pipeline. Un-normalising in get_cost instead would be wrong under stable-worldmodel 0.1.1, whose CEM
solver passes the same info dict on every iteration.
"""
import importlib.util
import os
import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from torch import nn

METHODS = ("smwm", "sigreg", "forward_only")          # the methods SMWM builds with build_jepa
SHARED_NAMES = ("eval", "jepa", "module", "utils", "train")   # top-level module names both repos use
_planning = None


def smwm_dir():
    """The SMWM clone: $SMWM_DIR, or `sensorimotor-world-model` next to this repo."""
    d = Path(os.environ.get("SMWM_DIR") or Path(__file__).resolve().parents[3] / "sensorimotor-world-model").expanduser().resolve()
    assert (d / "planning" / "eval.py").exists(), f"no SMWM clone at {d}: git clone it there or set SMWM_DIR"
    return d


def load_planning():
    """SMWM's planning/eval.py as a module (for its build_jepa), without disturbing this repo's imports.

    Both repos have top-level modules called module, utils, eval and train, and SMWM's eval.py puts its folder first
    on sys.path. So: set aside this process's modules of those names, import with planning/ first on the path, then
    put the path, the modules and the environment variables SMWM's eval.py sets back as they were. SMWM's modules
    stay reachable as _smwm_<name>."""
    global _planning
    if _planning is not None:
        return _planning
    planning = smwm_dir() / "planning"
    stash = {n: sys.modules.pop(n) for n in SHARED_NAMES if n in sys.modules}
    path, env = list(sys.path), {k: os.environ.get(k) for k in ("REPO_ROOT", "MUJOCO_GL")}
    sys.path.insert(0, str(planning))
    try:
        spec = importlib.util.spec_from_file_location("_smwm_eval", planning / "eval.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        theirs = {n: sys.modules[n] for n in SHARED_NAMES if n in sys.modules}
        for n in ("jepa", "module"):
            assert planning in Path(theirs[n].__file__).resolve().parents, f"{n} was imported from {theirs[n].__file__}, not from {planning}"
    finally:
        sys.path[:] = path
        for n in SHARED_NAMES:
            sys.modules.pop(n, None)
        sys.modules.update(stash)
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
    sys.modules.update({f"_smwm_{n}": m for n, m in theirs.items()}, _smwm_eval=mod)
    _planning = mod
    return mod


class SMWMAdapter(nn.Module):
    """`cfg`: the SMWM run's config (what its build_jepa reads; import_ckpt.py stores it in config.json)."""

    def __init__(self, cfg):
        super().__init__()
        cfg = cfg if isinstance(cfg, DictConfig) else OmegaConf.create(cfg)
        method = cfg.get("method", "smwm")
        assert method in METHODS, f"SMWM method {method!r} is not built by build_jepa; supported: {METHODS}"
        self.model = load_planning().build_jepa(cfg)
        self.model.pixel_mean.zero_()   # frames arrive ImageNet-normalised (see the module docstring); these two
        self.model.pixel_std.fill_(1.0)  # buffers are not part of the weights (persistent=False)

    @staticmethod
    def _check(info, *keys):
        for k in keys:
            assert info[k].is_floating_point(), f"{k}: the SMWM adapter takes ImageNet-normalised float frames, got {info[k].dtype}"

    def encode(self, info):
        self._check(info, "pixels")
        return self.model.encode(info)

    def get_cost(self, info_dict, action_candidates):
        self._check(info_dict, "pixels", "goal")
        return self.model.get_cost(info_dict, action_candidates)

    def predict(self, emb, act_emb):
        return self.model.predict(emb, act_emb)

    def predict_action(self, z_t, z_tp1):
        return self.model.predict_action(z_t, z_tp1)

    def rollout(self, info, action_sequence):
        self._check(info, "pixels")
        return self.model.rollout(info, action_sequence)

    def criterion(self, info_dict):
        return self.model.criterion(info_dict)

    @property
    def action_encoder(self):
        return self.model.action_encoder

    @property
    def history_size(self):
        return int(self.model.predictor.num_frames)
