"""How fast can train.py's data pipeline go on its own, and where does a sample's CPU time go?

Builds exactly the dataset, transform chain and DataLoader train.py uses (train.build_data), with no model, and
reports three things:

  1. the dataset class stable_worldmodel gives us, where its source lives, the source of the class(es) defining
     __getitem__ (how the HDF5 file is opened and which frames are read), and the raw sample's keys/dtypes/shapes;
  2. per-sample CPU cost in ONE process with one torch thread (what a DataLoader worker has): the raw read, then
     each transform of the chain timed separately;
  3. the DataLoader's throughput (batches/s, samples/s) at the configured num_workers, i.e. the ceiling on
     training it/s, plus the size of a batch and the time to copy it to the GPU.

Takes train.py's key=value overrides, plus:
  bench_samples=200   samples timed in part 2
  bench_batches=100   batches timed in part 3 (after bench_warmup=10)
  bench_source=1      print the dataset class source in part 1 (0 = only its path)

  python bench_loader.py data=tworoom distractor=rect2 num_workers=6 data.dataset.name=/path/to/tworoom.h5
See scripts/bench_loader_rorqual.sh for the Rorqual job.
"""
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train  # noqa: E402  (also puts the repo root on sys.path)


def pop_bench_args(argv):
    opts = dict(bench_samples=200, bench_batches=100, bench_warmup=10, bench_source=1)
    rest = []
    for a in argv:
        k, _, v = a.lstrip("+").partition("=")
        if k in opts:
            opts[k] = int(v)
        else:
            rest.append(a)
    return opts, rest


def describe(x):
    if torch.is_tensor(x) or isinstance(x, np.ndarray):
        return f"{type(x).__name__} {x.dtype} {tuple(x.shape)}"
    return f"{type(x).__name__} {x!r}"[:80]


def library_facts(dataset, show_source):
    cls = type(dataset)
    print(f"dataset class: {cls.__module__}.{cls.__qualname__}")
    try:
        print(f"defined in:    {inspect.getsourcefile(cls)}")
    except TypeError:
        pass
    print("MRO:           " + " -> ".join(f"{c.__module__}.{c.__qualname__}" for c in cls.__mro__))
    for attr in ("h5_path", "path", "file", "h5", "_file", "_h5", "num_steps", "frameskip", "keys_to_load", "keys_to_cache"):
        if hasattr(dataset, attr):
            print(f"  .{attr} = {describe(getattr(dataset, attr))}")
    if show_source:  # every library class on the MRO, so the file opening and the frame indexing are both visible
        for c in cls.__mro__:
            if not c.__module__.startswith(("stable_worldmodel", "stable_pretraining")):
                continue
            try:
                src = inspect.getsource(c)
            except (OSError, TypeError):
                continue
            print(f"\n----- source of {c.__module__}.{c.__qualname__} ({len(src.splitlines())} lines) -----\n{src}")
        print("----- end of source -----\n")


class TimedChain:
    """The transform chain with a stopwatch on each step. It is installed as the dataset's own transform, because
    stable_worldmodel applies the transform inside _load_slice, BEFORE __getitem__ reshapes `action` from
    [num_steps*frameskip, a] to [num_steps, frameskip*a] (the column normalisers expect the raw [., a] shape)."""

    def __init__(self, transforms):
        self.transforms = transforms
        self.last = {}

    def __call__(self, sample):
        for name, tf in self.transforms:
            t = time.perf_counter()
            sample = tf(sample)
            self.last[name] = time.perf_counter() - t
        return sample


def time_per_sample(dataset, transforms, n, rng):
    """Mean ms per sample: the h5 read (everything in __getitem__ but the transforms) and each transform, one thread."""
    saved, chain = dataset.transform, TimedChain(transforms)
    dataset.transform = chain
    idx = rng.choice(len(dataset), size=n + 5, replace=False)
    names = ["raw_read"] + [name for name, _ in transforms]
    cost = dict.fromkeys(names, 0.0)
    for k, i in enumerate(idx):
        t = time.perf_counter()
        dataset[int(i)]
        dt = dict(chain.last)
        dt["raw_read"] = time.perf_counter() - t - sum(dt.values())
        if k >= 5:  # the first few open the file and warm the caches
            for name in names:
                cost[name] += dt[name]
    dataset.transform = saved
    total = sum(cost.values())
    print(f"per-sample CPU cost, 1 process, torch threads = {torch.get_num_threads()}, {n} samples:")
    for name in names:
        print(f"  {name:<22s} {1e3 * cost[name] / n:8.3f} ms   {100 * cost[name] / total:5.1f}%")
    print(f"  {'total':<22s} {1e3 * total / n:8.3f} ms")
    return total / n


def main():
    opts, argv = pop_bench_args(sys.argv[1:])
    cfg = train.load_cfg(argv)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    print(f"distractor={cfg.distractor} stale_noise={cfg.stale_noise} num_workers={cfg.num_workers} "
          f"batch_size={cfg.loader.batch_size} prefetch_factor={cfg.loader.prefetch_factor} dataset={cfg.data.dataset.name}", flush=True)

    # ---- 1. the library's dataset and a raw sample
    print("\n===== 1. dataset =====")
    raw, name = train.load_raw_dataset(cfg)
    library_facts(raw, opts["bench_source"])
    print(f"len = {len(raw)}")
    sample = raw[0]
    print("raw sample (transform=None):")
    for k, v in sample.items():
        print(f"  {k:<14s} {describe(v)}")

    # ---- 2. per-sample cost, as one DataLoader worker sees it
    print("\n===== 2. per-sample cost =====", flush=True)
    dataset, transforms = train.build_transforms(cfg, raw, name)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # DataLoader workers run with one torch thread
    per_sample = time_per_sample(dataset, transforms, opts["bench_samples"], np.random.default_rng(cfg.seed))
    torch.set_num_threads(threads)
    bs, nw = cfg.loader.batch_size, cfg.num_workers
    print(f"=> {nw} workers can make at most ~{nw / (per_sample * bs):.2f} batches/s of {bs} "
          f"(collation, IPC and pinning not included)", flush=True)

    # ---- 3. the DataLoader itself
    print("\n===== 3. DataLoader throughput =====", flush=True)
    _, _, _, _, train_dl, _ = train.build_data(cfg)
    it = iter(train_dl)
    t = time.perf_counter()
    for _ in range(opts["bench_warmup"]):
        batch = next(it)
    print(f"warm-up: {opts['bench_warmup']} batches in {time.perf_counter() - t:.1f}s (worker start-up included)")
    n = opts["bench_batches"]
    waits = []
    t0 = time.perf_counter()
    for _ in range(n):
        t = time.perf_counter()
        batch = next(it)
        waits.append(time.perf_counter() - t)
    dt = time.perf_counter() - t0
    print(f"{n} batches in {dt:.1f}s: {n / dt:.2f} batches/s, {n * bs / dt:.0f} samples/s "
          f"(per batch: median {1e3 * np.median(waits):.1f} ms, p90 {1e3 * np.percentile(waits, 90):.1f} ms)")
    mb = sum(v.numel() * v.element_size() for v in batch.values() if torch.is_tensor(v)) / 2**20
    print("batch:")
    for k, v in batch.items():
        print(f"  {k:<14s} {describe(v)}  pinned={v.is_pinned() if torch.is_tensor(v) else '-'}")
    print(f"  total {mb:.0f} MB per batch")
    if torch.cuda.is_available():
        copies = []
        for _ in range(5):
            torch.cuda.synchronize(); t = time.perf_counter()
            _ = {k: v.to("cuda", non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            torch.cuda.synchronize(); copies.append(time.perf_counter() - t)
        print(f"host->GPU copy of one batch: {1e3 * np.median(copies):.1f} ms")
    print(f"\nSUMMARY distractor={cfg.distractor} num_workers={nw}: loader ceiling {n / dt:.2f} it/s, "
          f"{1e3 * per_sample:.2f} ms/sample CPU, {mb:.0f} MB/batch", flush=True)


if __name__ == "__main__":
    main()
