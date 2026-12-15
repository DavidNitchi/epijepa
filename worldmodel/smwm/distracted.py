"""This repo's distractors on the samples of SMWM's training dataset (stable-worldmodel 0.0.6, SMWM's venv).

SMWM's train.py builds its train and validation sets with swm.data.HDF5Dataset and has no hook for image
augmentation. `install` replaces that class, for the process, by the subclass below. It returns SMWM's own sample
(columns z-scored by SMWM's transform, frames still raw uint8) with the frames passed through the chain that
train.py's build_transforms applies in this repo, in the same order:

  wood* / rect*   EpisodeWood / EdgeRects on the raw frames, per episode (and per step for the rectangles)
  stale_noise     StaleNoise on the raw frames (training augmentation; see the note on window length below)
  28, s12         NoisePatch on the ImageNet-normalised image

SMWM's model takes uint8 frames or floats in [0, 1] and normalises them itself, so after NoisePatch the image is
mapped back to [0, 1]: the model then sees the patch at exactly the values this repo's models see. The other
distractors leave the frames uint8.

The episode and step columns the per-episode distractors need are read here and never added to the dataset's
keys_to_load: SMWM's train.py z-scores every column listed there.

Window length: SMWM trains on 2 frames per sample (5 steps apart), this repo on 4. The distractors proper do not
depend on it. StaleNoise does ("static" = unchanged within the window), so with SMWM it hides more.

distractor.py is loaded by its path: putting worldmodel/ on sys.path would shadow SMWM's `module` and `utils`.
"""
import importlib.util
import sys
import weakref
from pathlib import Path

import h5py
import numpy as np
import stable_worldmodel as swm
import torch


def _load_distractor():
    spec = importlib.util.spec_from_file_location("epiwm_distractor", Path(__file__).resolve().parents[1] / "distractor.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


D = _load_distractor()
MEAN, STD = (torch.tensor(v).view(1, 3, 1, 1) for v in (D.IMAGENET_MEAN, D.IMAGENET_STD))
OFF = ("", "0", "None")


class DistractedHDF5(swm.data.HDF5Dataset):
    settings = dict(distractor="0", stale_noise=0.0, stale_cells=1.0, seed=0)   # set by install()
    _live = weakref.WeakSet()

    def __init__(self, name, *args, **kwargs):
        # <name>_train.h5 and <name>_eval.h5 are links to ONE file here (scripts/train_smwm_rorqual.sh). HDF5 refuses to
        # open a file plainly, as the base class does to read the episode index, while the process holds it open in
        # SWMR mode, as SMWM's train.py leaves the train set before it builds the validation set. So release the
        # handles of the datasets built so far; each reopens its file on its next read.
        for other in self._live:
            if other.h5_file is not None:
                other.h5_file.close()
                other.h5_file = None
        super().__init__(name, *args, **kwargs)
        self._live.add(self)
        s, spec = self.settings, str(self.settings["distractor"])
        self._columns, self._steps, self._noise = {}, [], None
        per_episode = spec not in OFF and (D.is_wood(spec) or D.is_rect(spec))
        if spec in OFF and not s["stale_noise"]:
            return
        with h5py.File(self.h5_path, "r") as f:
            # SMWM resizes frames of another size in its transform, i.e. before this class sees them, whereas this
            # repo draws the distractors on the stored frames; refuse such files
            assert f["pixels"].shape[1:3] == (224, 224), f"{self.h5_path}: distractors are set up for 224x224 frames, got {f['pixels'].shape[1:3]}"
            if per_episode:
                ep_col = next((c for c in ("ep_idx", "episode_idx") if c in f), None)
                assert ep_col, f"distractor={spec} needs the dataset's episode column (ep_idx or episode_idx)"
                self._columns[ep_col] = f[ep_col][:]
                if D.is_rect(spec):
                    self._columns["step_idx"] = f["step_idx"][:]
        if per_episode and D.is_wood(spec):
            self._steps.append(D.WoodFrames(D.EpisodeWood(spec, seed=s["seed"]), ep_col))
        elif per_episode:
            self._steps.append(D.RectFrames(D.EdgeRects(spec, seed=s["seed"], env=D.rect_env(name)), ep_col))
        if s["stale_noise"]:
            self._steps.append(D.StaleNoise(s["stale_noise"], s["stale_cells"]))
        if spec not in OFF and not per_episode:
            self._noise = D.NoisePatch(spec)

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        if not self._steps and self._noise is None:
            return sample
        assert sample["pixels"].dtype == torch.uint8, f"expected SMWM's raw uint8 frames, got {sample['pixels'].dtype}"
        ep, start = self.clip_indices[idx]
        rows = self.offsets[ep] + start + np.arange(self.num_steps) * self.frameskip   # the rows of the sample's frames
        for name, col in self._columns.items():
            sample[name] = torch.from_numpy(np.asarray(col[rows]))
        for step in self._steps:
            sample = step(sample)
        for name in self._columns:
            del sample[name]
        if self._noise is not None:
            sample["pixels"] = self._noise((sample["pixels"].float() / 255 - MEAN) / STD) * STD + MEAN
        return sample


def install(distractor="0", stale_noise=0.0, stale_cells=1.0, seed=0):
    """Make swm.data.HDF5Dataset build DistractedHDF5 with these settings (the names train.py uses in this repo)."""
    DistractedHDF5.settings = dict(distractor=str(distractor), stale_noise=float(stale_noise), stale_cells=float(stale_cells), seed=int(seed))
    swm.data.HDF5Dataset = DistractedHDF5
