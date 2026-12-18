#!/bin/bash

# Fetch the three files the static-background distractor needs (worldmodel/distractor.py, EpisodeWood;
# distractor=wood / woodcube / woodreacher; also Cube's sliding rectangles, distractor=rect*). Run once on a LOGIN node (compute nodes have no internet):
#   cd $HOME/epijepa && bash scripts/download_wood_assets_rorqual.sh
# They come from MotionJEPA's planning code (Karmann et al., arXiv 2609.23881; MIT licence), whose protocol the
# distractor reproduces, pinned to one commit and checked against the checksums below:
#   wood_texture.png                 1536x1024 photograph; every episode shows one 224x224 crop of it
#   cube_static_background.npy       per-pixel median frame of LeWM's Cube data: what counts as background there
#   reacher_static_background.npy    the same for Reacher (woodreacher)
# They go to $STABLEWM_HOME/assets/wood (STABLEWM_HOME defaults to $SCRATCH/stablewm), with the licence text.
# 3.9 MB in total. Safe to re-run: files that are present and intact are kept.

set -eo pipefail

COMMIT=d732c4fc3dc8f33ed0ff1992d29f0017ed583d14
BASE="${WOOD_URL:-https://raw.githubusercontent.com/vivoTechResearch/motionjepa/$COMMIT}"
STABLEWM_HOME="${STABLEWM_HOME:-${SCRATCH:-$PWD}/stablewm}"
DEST="${EPIWM_WOOD_DIR:-$STABLEWM_HOME/assets/wood}"

# Outbound HTTPS from Rorqual login nodes goes through httpproxy; harmless elsewhere.
if command -v module >/dev/null 2>&1; then
    module load httpproxy 2>/dev/null || true
fi

mkdir -p "$DEST"
fetch() {  # fetch <path in the repository> <sha256>
    local out="$DEST/$(basename "$1")"
    if [ -s "$out" ] && echo "$2  $out" | sha256sum --check --status; then
        echo "have    $out"
        return
    fi
    echo "fetch   $BASE/$1"
    curl -fL --retry 5 --retry-delay 5 -o "$out.part" "$BASE/$1"
    echo "$2  $out.part" | sha256sum --check --status || { echo "ERROR: checksum mismatch for $1"; rm -f "$out.part"; exit 1; }
    mv "$out.part" "$out"
}
fetch assets/wood_texture.png              c09d7e1c36eb13877c4cc626410b2efc3401dfba3303e245812b7110e217c473
fetch assets/cube_static_background.npy    7755af0e3e5b01198db37e3087273deeb5bf0ff1eb135ddf9bd13abe46979a0f
fetch assets/reacher_static_background.npy 30c09d4845dc3ae0e2e0ec2b2d1370dfaaec94a17ab2cf9ba9cddbc35f9238b9
curl -fsL --retry 5 -o "$DEST/LICENSE_MOTIONJEPA" "$BASE/LICENSE" || echo "WARNING: could not fetch the licence text"
echo "wood assets ready in $DEST"
