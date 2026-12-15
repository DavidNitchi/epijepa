"""SMWM (github.com/petr-ivashkov/sensorimotor-world-model) as a baseline in this repo's pipeline. SMWM's own code is
used as it is, from a clone at $SMWM_DIR (default: next to this repo). See worldmodel/README.md, "SMWM baseline".

  adapter.py      an SMWM model behind the interface eval.py and the analysis scripts call   (this repo's venv)
  import_ckpt.py  an SMWM run -> $STABLEWM_HOME/checkpoints/<name>/{config.json, weights.pt}  (this repo's venv)
  reference.py    weights.pt and reference outputs of an SMWM run, by SMWM's own loader      (SMWM's venv)
  train_smwm.py   SMWM's train.py on frames with this repo's distractors (distracted.py)     (SMWM's venv)
"""
