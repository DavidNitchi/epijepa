"""Rename HF-transformers-4.x ViT keys in a released LeWM state dict to the transformers-5 layout.

  python convert_hf4_ckpt.py <src.pt> <dst.pt>

`rename_keys` is also used by smwm/import_ckpt.py: SMWM pins a transformers version that still writes the old layout.
"""
import re
import sys

RULES = [(r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.query", r"encoder.layers.\1.attention.q_proj"),
         (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.key", r"encoder.layers.\1.attention.k_proj"),
         (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.value", r"encoder.layers.\1.attention.v_proj"),
         (r"encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense", r"encoder.layers.\1.attention.o_proj"),
         (r"encoder\.encoder\.layer\.(\d+)\.intermediate\.dense", r"encoder.layers.\1.mlp.fc1"),
         (r"encoder\.encoder\.layer\.(\d+)\.output\.dense", r"encoder.layers.\1.mlp.fc2"),
         (r"encoder\.encoder\.layer\.(\d+)\.", r"encoder.layers.\1.")]


def rename_keys(sd):
    out = {}
    for k, v in sd.items():
        for pat, rep in RULES:
            k2 = re.sub(pat, rep, k)
            if k2 != k:
                k = k2
                break
        out[k] = v
    return out


if __name__ == "__main__":
    import torch

    src, dst = sys.argv[1], sys.argv[2]
    torch.save(rename_keys(torch.load(src, map_location="cpu")), dst)
    print(f"renamed -> {dst}")
