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
# If neither route is usable (torch + its CUDA wheels are ~4 GB), download the Linux wheels on a machine with a good
# connection (any OS, e.g. a laptop with this repo and the SMWM clone at the same commit), copy them over, and
# install from them here; only the few small packages not in the folder then come from PyPI:
#   laptop:  DOWNLOAD_WHEELS_TO=$HOME/smwm-wheels bash scripts/setup_smwm_rorqual.sh
#            rsync -av --partial $HOME/smwm-wheels/ <user>@rorqual.alliancecan.ca:/scratch/<user>/smwm-wheels/
#   Rorqual: WHEELS_DIR=$SCRATCH/smwm-wheels bash scripts/setup_smwm_rorqual.sh
# (DRAC's own wheelhouse is no substitute: its torch needs the module Python's environment, and the module Python
# would mix DRAC builds with PyPI ones.)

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
PKGS=(torch torchvision transformers lightning "stable-worldmodel[train]" stable-pretraining
      einops hydra-core omegaconf h5py hdf5plugin scikit-learn pillow)

# --- Download mode (another machine): the Linux x86-64 wheels of everything PKGS needs, at SMWM's pins -----------
if [ -n "${DOWNLOAD_WHEELS_TO:-}" ]; then
    mkdir -p "$DOWNLOAD_WHEELS_TO"
    DL="$(cd "$DOWNLOAD_WHEELS_TO" && pwd)"
    cp "$SMWM_DIR/uv.lock" "$DL/uv.lock"   # checked against Rorqual's clone at install time
    printf '%s\n' "${PKGS[@]}" | uv pip compile -q --python-version "$PYTHON_VERSION" \
        --python-platform x86_64-manylinux_2_28 -c "$CONSTRAINTS" --no-header --no-annotate -o "$DL/requirements.txt" -
    grep -v '^antlr4-python3-runtime==' "$DL/requirements.txt" > "$DL/wheels.txt"   # source-only on PyPI: left to Rorqual
    PLATFORMS=()   # pip matches wheel tags literally: list every manylinux level up to 2_28 (Rorqual: newer)
    for v in $(seq 28 -1 5); do PLATFORMS+=(--platform "manylinux_2_${v}_x86_64"); done
    PLATFORMS+=(--platform manylinux2014_x86_64 --platform manylinux2010_x86_64 --platform manylinux1_x86_64)
    uvx --from pip pip download --only-binary=:all: --no-deps "${PLATFORMS[@]}" --python-version "$PYTHON_VERSION" \
        --implementation cp --abi "cp${PYTHON_VERSION/./}" -r "$DL/wheels.txt" -d "$DL"
    echo "$(wc -l < "$DL/wheels.txt" | tr -d ' ') wheels ($(du -sh "$DL" | cut -f1)) in $DL. Copy the folder to Rorqual, then there:"
    echo "  WHEELS_DIR=/path/to/$(basename "$DL") bash scripts/setup_smwm_rorqual.sh"
    exit 0
fi

if [ ! -x "$SMWM_VENV/bin/python" ]; then
    uv venv --python "$PYTHON_VERSION" "$SMWM_VENV"
fi

# --- Wheels copied from another machine (DOWNLOAD_WHEELS_TO above): install them all first, no network ----------
if [ -n "${WHEELS_DIR:-}" ]; then
    if [ ! -f "$WHEELS_DIR/wheels.txt" ]; then
        echo "ERROR: $WHEELS_DIR has no wheels.txt: fill it with DOWNLOAD_WHEELS_TO=... on the other machine."
        exit 1
    fi
    if ! cmp -s "$WHEELS_DIR/uv.lock" "$SMWM_DIR/uv.lock"; then
        echo "ERROR: the wheels were downloaded for another SMWM uv.lock: check out the same SMWM commit on both machines."
        exit 1
    fi
    export UV_LINK_MODE="${UV_LINK_MODE:-copy}"   # uv's cache and the venv are on different filesystems
    uv pip install --python "$SMWM_VENV/bin/python" --no-index --no-deps --find-links "$WHEELS_DIR" -r "$WHEELS_DIR/wheels.txt"
    # The install below keeps these (they satisfy the pins). Make sure it would not fetch any of the big ones anyway.
    DRY="$(uv pip install --dry-run --python "$SMWM_VENV/bin/python" -c "$CONSTRAINTS" "${PKGS[@]}" 2>&1)" || { echo "$DRY"; exit 1; }
    LEFT="$(sed -n 's/^ + //p' <<<"$DRY")"
    echo "Still to fetch from PyPI: ${LEFT:-nothing}" | tr '\n' ' '; echo
    if grep -qE '^(torch|torchvision|triton|nvidia-)' <<<"$LEFT"; then
        echo "ERROR: the install would still download torch/CUDA wheels; not continuing."
        exit 1
    fi
fi

uv pip install --python "$SMWM_VENV/bin/python" -c "$CONSTRAINTS" "${PKGS[@]}"

cd "$SMWM_DIR/planning"   # SMWM's own modules import
"$SMWM_VENV/bin/python" - <<'PYEOF'
from importlib.metadata import version
import torch, train, eval  # noqa: F401,E401  (SMWM's train.py and eval.py: everything the training job imports)
print("SMWM environment OK:", ", ".join(f"{p} {version(p)}" for p in
      ("torch", "torchvision", "transformers", "lightning", "stable-worldmodel", "stable-pretraining", "numpy")))
PYEOF
echo "venv ready at $SMWM_VENV"
echo "Next: mkdir -p outs && sbatch --export=ALL,ENV_NAME=cube scripts/train_smwm_rorqual.sh"
