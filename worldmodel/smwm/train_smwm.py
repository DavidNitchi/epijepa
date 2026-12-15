"""SMWM's train.py, unchanged, on frames with this repo's distractors. Runs in SMWM's own environment.

  source $SMWM_DIR/.venv/bin/activate
  python worldmodel/smwm/train_smwm.py data=reacher method=smwm seed=0 subdir=smwm_reacher_s0_noiserect2 +distractor=rect2

Every argument is SMWM's (hydra overrides of planning/config/train.yaml). Three more are read here, under the names
this repo's train.py uses, and left on the command line so that hydra records them in the run's config.yaml:

  +distractor=<spec>   28, s12, wood, woodcube, woodreacher, rect<N>[s<stride>]   (worldmodel/distractor.py)
  +stale_noise=<p>  +stale_cells=<c>                                             (training augmentation)

The per-episode distractors are seeded with the run's seed, as in this repo. Without them this is `python train.py`.
SMWM's train.py is executed as the main script (not imported), so hydra finds its config folder as usual; the only
thing changed in the process is the dataset class it instantiates (distracted.py).

Data: SMWM reads <name>_train.h5 and <name>_eval.h5 from $EXTERNAL_DATA_ROOT; scripts/train_smwm_rorqual.sh links
both to this repo's dataset file. Runs go to $RUNS_ROOT/<subdir>.
"""
import runpy
import sys

import distracted
from adapter import smwm_dir


def override(name, default):
    hits = [a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a and a.split("=", 1)[0].lstrip("+") == name]
    return hits[-1] if hits else default


if __name__ == "__main__":
    train_py = smwm_dir() / "planning" / "train.py"
    distracted.install(distractor=override("distractor", "0"), stale_noise=override("stale_noise", 0.0),
                       stale_cells=override("stale_cells", 1.0), seed=override("seed", 0))
    print(f"[train_smwm] {train_py} with {distracted.DistractedHDF5.settings}", flush=True)
    sys.path.insert(0, str(train_py.parent))
    sys.argv[0] = str(train_py)
    runpy.run_path(str(train_py), run_name="__main__")
