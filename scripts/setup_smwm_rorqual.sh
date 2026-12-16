#!/bin/bash

# One-time environment bootstrap for the SMWM baseline on DRAC Rorqual. Run on a LOGIN node, after cloning SMWM next
# to this repo (see scripts/train_smwm_rorqual.sh):
#   bash scripts/setup_smwm_rorqual.sh
# Builds the venv that scripts/train_smwm_rorqual.sh trains in ($SMWM_DIR/.venv). Safe to re-run.
#
# Instead of `uv sync --locked` (all ~250 packages of SMWM's lock file: Jupyter, the simulators, wandb, datasets,
# OpenCV, ...), this installs only what SMWM's train.py and worldmodel/smwm/{train_smwm,reference}.py import, AT THE
# VERSIONS OF SMWM'S LOCK FILE: `uv export` turns uv.lock into a constraints file (no network needed) and every
# package, direct or transitive, is held to it. So torch, torchvision, transformers, lightning, stable-worldmodel,
# stable-pretraining and numpy are exactly the ones SMWM pins. The simulators are not needed: SMWM models are
# evaluated in this repo's venv.
#
# If downloads from the login node are slow:
#   USE_PROXY=0 bash scripts/setup_smwm_rorqual.sh      # the other network route: by default this script loads the
#                                                       # httpproxy module, as scripts/setup_rorqual_env.sh does
#                                                       # (that is how this repo's venv was installed); 0 unloads it
#                                                       # and clears the proxy variables
#   UV_CONCURRENT_DOWNLOADS=4 bash scripts/setup_smwm_rorqual.sh   # fewer parallel connections (uv's default is 50)
# If neither route is usable, fill a uv cache on another Linux x86-64 machine with a good connection and install
# from it here without the network (same uv version on both machines):
#   there:  UV_CACHE_DIR=$PWD/uv-cache bash scripts/setup_smwm_rorqual.sh && tar cf uv-cache.tar uv-cache
#   copy uv-cache.tar to Rorqual (scp / rsync / Globus), `tar xf` it, then
#   here:   UV_CACHE_DIR=/path/to/uv-cache UV_OFFLINE=1 bash scripts/setup_smwm_rorqual.sh

set -eo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SMWM_DIR="${SMWM_DIR:-$(dirname "$REPO_DIR")/sensorimotor-world-model}"
SMWM_VENV="${SMWM_VENV:-$SMWM_DIR/.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"   # SMWM requires >=3.12,<3.13

if [ ! -f "$SMWM_DIR/uv.lock" ]; then
    echo "ERROR: no SMWM clone at $SMWM_DIR. git clone https://github.com/petr-ivashkov/sensorimotor-world-model there (or set SMWM_DIR)."
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv not found on PATH. Install it once on the login node:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh    (then open a new shell)"
    exit 1
fi
if command -v module >/dev/null 2>&1; then
    if [ "${USE_PROXY:-1}" = 1 ]; then
        module load httpproxy 2>/dev/null || true
    else
        module unload httpproxy 2>/dev/null || true
        unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
    fi
fi
echo "proxy: ${https_proxy:-${HTTPS_PROXY:-none}}"

CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
(cd "$SMWM_DIR" && uv export --locked --offline --no-hashes --no-emit-project -q -o "$CONSTRAINTS")

if [ ! -x "$SMWM_VENV/bin/python" ]; then
    uv venv --python "$PYTHON_VERSION" "$SMWM_VENV"
fi
uv pip install --python "$SMWM_VENV/bin/python" -c "$CONSTRAINTS" \
    torch torchvision transformers lightning "stable-worldmodel[train]" stable-pretraining \
    einops hydra-core omegaconf h5py hdf5plugin scikit-learn pillow

cd "$SMWM_DIR/planning"   # SMWM's own modules import
"$SMWM_VENV/bin/python" - <<'PYEOF'
from importlib.metadata import version
import torch, train, eval  # noqa: F401,E401  (SMWM's train.py and eval.py: everything the training job imports)
print("SMWM environment OK:", ", ".join(f"{p} {version(p)}" for p in
      ("torch", "torchvision", "transformers", "lightning", "stable-worldmodel", "stable-pretraining", "numpy")))
PYEOF
echo "venv ready at $SMWM_VENV"
echo "Next: mkdir -p outs && sbatch --export=ALL,ENV_NAME=cube scripts/train_smwm_rorqual.sh"
