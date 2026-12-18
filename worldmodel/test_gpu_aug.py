"""Equivalence tests for the throughput changes: the GPU image pipeline (gpu_aug.py) against the CPU transforms it
replaces, the depth-1 fast path of epiplexity.action_centred, and h5py's strided read (data_fast.py).

  python worldmodel/test_gpu_aug.py        # CPU; also on CUDA when available. Needs torch and numpy only
                                           # (h5py and torchvision tests run when those are installed)
smoke_test.py runs it too. bench_loader.py repeats the image check on the real dataset and transform chain.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from distractor import IMAGENET_MEAN, IMAGENET_STD, EdgeRects, NoisePatch, RectFrames  # noqa: E402
from epiplexity import LatentReservoir, action_centred  # noqa: E402
from gpu_aug import GpuEdgeRects, GpuPipeline, preprocess  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def compare_uint8(a, b, what):
    """At most 1 grey level apart, and almost everywhere identical (GPU float rounding can flip a .5 blend)."""
    d = (a.to(torch.int16) - b.to(torch.int16)).abs()
    exact = (d == 0).float().mean().item()
    assert d.max().item() <= 1 and exact > 0.999, f"{what}: max |diff| {d.max().item()}, exact {exact:.6f}"
    return exact


def test_rects():
    g = torch.Generator().manual_seed(0)
    B, T, S = 6, 4, 224
    assets = tempfile.mkdtemp()   # a synthetic cube_static_background.npy (128 px: exercises the resize), with holes
    bg = torch.randint(0, 256, (128, 128, 3), generator=g).numpy().astype(np.int16)
    bg[:8, :8] = -1
    np.save(f"{assets}/cube_static_background.npy", bg)
    bg224 = torch.from_numpy(bg[np.rint(np.linspace(0, 127, S)).astype(int)[:, None], np.rint(np.linspace(0, 127, S)).astype(int)[None]])
    for spec, env in (("rect2", "tworoom"), ("rect2s5", "tworoom"), ("rect3", "tworoom"), ("rect2", "reacher"),
                      ("rect2", "cube"), ("rect3", "pusht")):
        cpu = EdgeRects(spec, seed=3072, env=env, assets=assets)
        n_ep = 40
        gpu = GpuEdgeRects(cpu, n_ep)
        for kind in ("random", "scene"):
            if kind == "random":   # every alpha and colour combination
                frames = torch.randint(0, 256, (B, T, 3, S, S), generator=g, dtype=torch.uint8)
                if env in ("cube", "pusht"):  # half of the pixels show background (within tolerance), or nothing is drawn
                    back = torch.rand((B, T, 1, S, S), generator=g) < 0.5
                    if env == "cube":
                        near = (bg224.permute(2, 0, 1) + torch.randint(-8, 9, (B, T, 3, S, S), generator=g)).clamp(0, 255)
                    else:
                        near = torch.randint(245, 256, (B, T, 3, S, S), generator=g)
                    frames = torch.where(back, near.to(torch.uint8), frames)
            else:                  # white floor, black walls, a red blob near the edge: the TwoRoom look
                frames = torch.full((B, T, 3, S, S), 255, dtype=torch.uint8)
                frames[..., 100:110, :] = 0
                frames[..., 0, 10:25, 30:45] = 255; frames[..., 1:, 10:25, 30:45] = 40
            ep = torch.randint(0, n_ep, (B,), generator=g)
            steps = torch.randint(0, 400, (B, T), generator=g)
            ref = torch.stack([RectFrames(cpu, "ep_idx")({"pixels": frames[b].clone(), "ep_idx": torch.full((T, 1), int(ep[b])),
                                                           "step_idx": steps[b]})["pixels"] for b in range(B)])
            for dev in DEVICES:
                out = gpu(frames.to(dev), ep.to(dev), steps.to(dev)).cpu()
                exact = compare_uint8(out, ref, f"{spec} {env} {kind} {dev}")
            if kind == "random":  # (on the white "scene" Reacher's rule keeps every pixel in front: nothing to draw)
                assert not torch.equal(ref, frames), "the rectangles must be drawn"
        print(f"  GpuEdgeRects == EdgeRects  {spec:8s} {env:8s} (exact {exact:.6f})")


def test_preprocess():
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 256, (2, 4, 3, 224, 224), generator=g, dtype=torch.uint8)
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
    ref = (x.float() / 255.0 - mean) / std
    for dev in DEVICES:
        assert torch.allclose(preprocess(x.to(dev), IMAGENET_MEAN, IMAGENET_STD, 224).cpu(), ref, atol=1e-6)
    try:  # what utils.get_img_preprocessor does, in torchvision terms (eval.py spells it out the same way)
        from torchvision.transforms import v2
    except ImportError:
        print("  preprocess == formula (torchvision not installed: reference transform skipped)")
        return
    tv = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD), v2.Resize(224)])
    for shape in ((224, 224), (64, 64), (96, 128)):
        y = torch.randint(0, 256, (4, 3, *shape), generator=g, dtype=torch.uint8)
        want = tv(v2.functional.to_image(y))
        got = preprocess(y, IMAGENET_MEAN, IMAGENET_STD, 224)
        assert got.shape == want.shape, (got.shape, want.shape)
        tol = 1e-6 if shape == (224, 224) else 1e-4
        assert torch.allclose(got, want, atol=tol), (shape, (got - want).abs().max())
    print("  preprocess == torchvision ToDtype(scale) + Normalize + Resize")


def test_pipeline():
    g = torch.Generator().manual_seed(2)
    B, T = 4, 4
    frames = torch.randint(0, 256, (B, T, 3, 224, 224), generator=g, dtype=torch.uint8)
    ep = torch.randint(0, 20, (B, 1), generator=g).expand(B, T).to(torch.int32)
    steps = torch.randint(0, 300, (B, T), generator=g)
    rects = EdgeRects("rect2", seed=5, env="tworoom")
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
    ref = torch.stack([(RectFrames(rects, "ep_idx")({"pixels": frames[b].clone(), "ep_idx": ep[b],
                                                      "step_idx": steps[b]})["pixels"].float() / 255.0 - mean) / std
                       for b in range(B)])
    pipe = GpuPipeline(IMAGENET_MEAN, IMAGENET_STD, 224, rects=GpuEdgeRects(rects, 20), ep_col="ep_idx")
    for dev in DEVICES:
        out = pipe({"pixels": frames.to(dev), "ep_idx": ep.to(dev), "step_idx": steps.to(dev)})["pixels"].cpu()
        d = (out - ref).abs()
        assert d.max() < 1.01 / 255 / min(IMAGENET_STD) and (d < 1e-6).float().mean() > 0.999, d.max()
    # noise patch on the batch: per frame, in place of what it covers, on the batch's device
    noisy = GpuPipeline(IMAGENET_MEAN, IMAGENET_STD, 224, noise=NoisePatch("28"))
    for dev in DEVICES:
        out = noisy({"pixels": frames.to(dev)})["pixels"]
        assert out.device.type == dev and out.shape == (B, T, 3, 224, 224)
        clean = preprocess(frames.to(dev), IMAGENET_MEAN, IMAGENET_STD, 224)
        changed = (out != clean).any(2)
        assert changed[..., :28, 196:].float().mean() > 0.9 and not changed[..., 28:, :].any() and not changed[..., :, :196].any()
    print("  GpuPipeline (rect2 + preprocess, and noise patch 28) == CPU chain")


def test_action_centred():
    torch.manual_seed(3)
    res = LatentReservoir(16, 6, 12, seed=4000, depth=1)

    class Plain(torch.nn.Module):  # the same reservoir behind an interface the fast path does not recognise
        def forward(self, z, a):
            return res(z, a)

    for _ in range(2):
        z = torch.randn(48, 16, requires_grad=True)
        a = torch.randn(48, 6, requires_grad=True)
        fast, slow = action_centred(res, z, a), action_centred(Plain(), z, a)
        assert torch.allclose(fast, slow, atol=1e-5), (fast - slow).abs().max()
        w = torch.randn_like(fast)
        gf = torch.autograd.grad((fast * w).sum(), (z, a))
        gs = torch.autograd.grad((slow * w).sum(), (z, a))
        assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(gf, gs))
    deep = LatentReservoir(16, 6, 12, seed=4000, depth=2)  # depth 2 keeps the full path
    assert action_centred(deep, z, a).shape == (48, 12)
    print("  action_centred depth-1 fast path == full path (values and gradients)")


def test_strided_h5():
    try:
        import h5py
    except ImportError:
        print("  strided h5 read: h5py not installed, skipped")
        return
    import tempfile
    rng = np.random.default_rng(0)
    pix = rng.integers(0, 256, (200, 32, 32, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        with h5py.File(f"{d}/x.h5", "w") as f:
            f.create_dataset("pixels", data=pix, chunks=(1, 32, 32, 3), compression="gzip")
            f.create_dataset("step_idx", data=np.arange(200))
        with h5py.File(f"{d}/x.h5", "r") as f:
            for s in (0, 7, 180, 183):  # data_fast.StridedHDF5Dataset: one read per kept frame (also for a short tail)
                for end in (s + 20, min(s + 17, 200)):
                    assert np.array_equal(np.stack([f["pixels"][i] for i in range(s, end, 5)]), f["pixels"][s:end][::5])
    print("  per-frame h5 read == full read then [::frameskip]")
    try:
        from stable_worldmodel.data.formats.hdf5 import HDF5Dataset
        from data_fast import fast_dataset
    except ImportError:
        print("  StridedHDF5Dataset: stable_worldmodel not installed, skipped")
        return
    # the class itself, on both layouts: 100 frames per chunk (released datasets: read like the library) and one
    # frame per chunk (rechunked / collect.py: per-frame reads); NaN final actions as in TwoRoom
    lens = np.array([90, 130, 60, 120])
    n = int(lens.sum())
    pix = rng.integers(0, 256, (n, 16, 16, 3), dtype=np.uint8)
    act = rng.normal(size=(n, 2)).astype(np.float32)
    act[np.cumsum(lens) - 1] = np.nan
    kw = dict(num_steps=4, frameskip=5, keys_to_load=["pixels", "action", "step_idx"], keys_to_cache=["action"])
    with tempfile.TemporaryDirectory() as d:
        for c0 in (100, 1):
            with h5py.File(f"{d}/{c0}.h5", "w") as f:
                f.create_dataset("pixels", data=pix, chunks=(c0, 16, 16, 3), compression="gzip")
                f.create_dataset("action", data=act)
                f.create_dataset("step_idx", data=np.concatenate([np.arange(k) for k in lens]))
                f.create_dataset("ep_len", data=lens)
                f.create_dataset("ep_offset", data=np.concatenate([[0], np.cumsum(lens)[:-1]]))
            stock = HDF5Dataset(path=f"{d}/{c0}.h5", **kw)
            fast = fast_dataset(HDF5Dataset(path=f"{d}/{c0}.h5", **kw))
            assert type(fast).__name__ == "StridedHDF5Dataset"
            for i in range(0, len(stock), 7):
                a, b = stock[i], fast[i]
                assert torch.equal(a["pixels"], b["pixels"]) and torch.equal(a["step_idx"], b["step_idx"])
                assert torch.equal(a["action"].nan_to_num(7.0), b["action"].nan_to_num(7.0))
            assert fast._dsets["pixels"][1] == (c0 == 1), "per-frame reads exactly when one frame per chunk"
    print("  StridedHDF5Dataset == HDF5Dataset on 100-frame and 1-frame chunked files")


if __name__ == "__main__":
    print(f"devices: {DEVICES}")
    test_rects()
    test_preprocess()
    test_pipeline()
    test_action_centred()
    test_strided_h5()
    print("gpu_aug tests passed")
