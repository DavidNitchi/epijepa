"""Rewrite an HDF5 dataset with one frame per chunk: identical data, cheaper random reads for training.

The released LeWM datasets store their frames 100 to a compressed chunk (TwoRoom: pixels chunks=(100, 224, 224, 3),
Blosc). HDF5 decompresses whole chunks, so every training sample (4 frames, 5 apart) decompresses one or two 15 MB
chunks to use 0.6 MB: ~4 ms per sample, most of a DataLoader worker's time (timing_outs/bench-loader-28846370.out).
With one frame per chunk worker/data_fast.py reads just the 4 frames (~10x less work).

What it writes: every group, dataset and attribute as in the source. Frame datasets (ndim >= 3 and chunked more than
one frame per chunk) are rewritten with chunks=(1, *frame_shape) and Zstd level 3 (the codec collect.py uses for
Scene); everything else is copied as is (H5Ocopy, same layout and filters). A file that needs nothing is left alone.

Safety: the output goes to <src>.rechunk.tmp; it is then checked against the source (same tree, shapes, dtypes and
attributes; every chunk written; every dataset equal in full, NaN-aware, frames compared in parallel).
Only with --swap, and only if the check passed, is the source renamed to <src>.chunk<N> and the new file moved to
the source path, so training, evaluation and staging pick it up unchanged. Delete <src>.chunk<N> once a run on the
new file looks right.

  python scripts/rechunk_h5.py $SCRATCH/stablewm/datasets/tworoom.h5 --workers 16 --swap
  python scripts/rechunk_h5.py SRC --verify-only OUT       # re-run only the check of an existing output
Rorqual: scripts/rechunk_rorqual.sh (CPU-only job).
"""
import argparse
import io
import os
import sys
import time
from collections import deque
from itertools import islice
from multiprocessing import get_context

import h5py
import hdf5plugin
import numpy as np


def needs_rechunk(d):
    return isinstance(d, h5py.Dataset) and d.ndim >= 3 and d.chunks is not None and d.chunks[0] > 1


def frame_datasets(f):
    out = []
    f.visititems(lambda name, obj: out.append(name) if needs_rechunk(obj) else None)
    return out


# ---- workers: decompress one source block, compress it frame by frame / compare it with the new file ---------
_SRC = _OUT = None


def _init(src, out=None):
    global _SRC, _OUT
    _SRC = h5py.File(src, "r")
    _OUT = h5py.File(out, "r") if out else None


def _encode(task):
    """Frames [a, b) of dataset `name`, compressed one per chunk exactly as the HDF5 Zstd filter writes them."""
    name, a, b, clevel = task
    x = _SRC[name][a:b]
    with h5py.File(io.BytesIO(), "w") as m:  # in memory: let HDF5's own filter produce the chunk bytes
        d = m.create_dataset("x", data=x, chunks=(1, *x.shape[1:]), **hdf5plugin.Zstd(clevel=clevel))
        zero = (0,) * (x.ndim - 1)
        return a, [d.id.read_direct_chunk((i, *zero)) for i in range(b - a)]


def _compare(task):
    name, a, b = task
    return a, b, np.array_equal(_SRC[name][a:b], _OUT[name][a:b])


def ordered_map(pool, fn, tasks, depth):
    """pool.imap with at most `depth` tasks in flight, so results (MBs each) cannot pile up in memory."""
    tasks = iter(tasks)
    pending = deque(pool.apply_async(fn, (t,)) for t in islice(tasks, depth))
    while pending:
        r = pending.popleft().get()
        nxt = next(tasks, None)
        if nxt is not None:
            pending.append(pool.apply_async(fn, (nxt,)))
        yield r


def blocks(v):
    """[a, b) ranges aligned to the source's chunks along the first axis."""
    n, c0 = v.shape[0], v.chunks[0]
    return [(a, min(a + c0, n)) for a in range(0, n, c0)]


# ---- copy ---------------------------------------------------------------------------------------------------
def copy_attrs(src, dst):
    for k, v in src.attrs.items():
        dst.attrs[k] = v


def rechunk(src_path, out_path, workers, clevel):
    with h5py.File(src_path, "r") as s:
        todo = frame_datasets(s)
    if not todo:
        return False
    ctx = get_context("spawn")
    t0 = time.time()
    with ctx.Pool(workers, initializer=_init, initargs=(src_path,)) as pool, \
            h5py.File(src_path, "r") as s, h5py.File(out_path, "w") as o:
        copy_attrs(s, o)

        def walk(gs, go):
            for k, v in gs.items():
                if isinstance(v, h5py.Group):
                    copy_attrs(v, go.create_group(k))
                    walk(v, go[k])
                elif needs_rechunk(v):
                    write_frames(v, go, k)
                else:
                    gs.copy(v, go, name=k)
                    print(f"  copied {v.name} {v.shape} {v.dtype}", flush=True)

        def write_frames(v, go, k):
            n = v.shape[0]
            d = go.create_dataset(k, shape=v.shape, dtype=v.dtype, maxshape=v.maxshape, chunks=(1, *v.shape[1:]),
                                  fillvalue=v.fillvalue, **hdf5plugin.Zstd(clevel=clevel))
            copy_attrs(v, d)
            zero, done, t1, step = (0,) * (v.ndim - 1), 0, time.time(), max(1, n // 20)
            for a, chunks in ordered_map(pool, _encode, [(v.name, a, b, clevel) for a, b in blocks(v)], 4 * workers):
                for i, (mask, raw) in enumerate(chunks):
                    d.id.write_direct_chunk((a + i, *zero), raw, mask)
                if (done + len(chunks)) // step > done // step:
                    r = (done + len(chunks)) / (time.time() - t1)
                    print(f"  {v.name}: {done + len(chunks)}/{n} frames, {r:.0f} frames/s, "
                          f"~{(n - done - len(chunks)) / r / 60:.1f} min left", flush=True)
                done += len(chunks)
            print(f"  rechunked {v.name} {v.shape}: chunks {v.chunks} -> {d.chunks}, "
                  f"{(time.time() - t1) / 60:.1f} min", flush=True)

        walk(s, o)
    print(f"wrote {out_path} in {(time.time() - t0) / 60:.1f} min: {os.path.getsize(src_path) / 1e9:.2f} GB -> "
          f"{os.path.getsize(out_path) / 1e9:.2f} GB", flush=True)
    return True


# ---- check --------------------------------------------------------------------------------------------------
def same_array(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in "fc":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def verify(src_path, out_path, workers):
    """Raise AssertionError unless out holds the same data as src, with every frame dataset one frame per chunk."""
    t0 = time.time()
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(src_path, out_path)) as pool, \
            h5py.File(src_path, "r") as s, h5py.File(out_path, "r") as o:
        names_s, names_o = [], []
        s.visit(names_s.append)
        o.visit(names_o.append)
        assert sorted(names_s) == sorted(names_o), (sorted(set(names_s) ^ set(names_o)))
        for obj in (s, *(s[k] for k in names_s)):
            other = o[obj.name]
            assert sorted(obj.attrs) == sorted(other.attrs), f"attributes differ on {obj.name}"
            for k in obj.attrs:
                assert same_array(obj.attrs[k], other.attrs[k]), f"attribute {obj.name}@{k} differs"
            if not isinstance(obj, h5py.Dataset):
                continue
            assert (obj.shape, obj.dtype) == (other.shape, other.dtype), (obj.name, obj.shape, other.shape)
            if needs_rechunk(obj):
                assert other.chunks[0] == 1, f"{obj.name} is not one frame per chunk: {other.chunks}"
                n = obj.shape[0]
                written = other.id.get_num_chunks()
                assert written == n, f"{obj.name}: {written} of {n} chunks written"
                for a, b, same in ordered_map(pool, _compare, [(obj.name, a, b) for a, b in blocks(obj)], 4 * workers):
                    assert same, f"{obj.name}[{a}:{b}] differs"
                print(f"  ok {obj.name}: all {n} frames equal, {written} chunks of {other.chunks}", flush=True)
            elif obj.size * obj.dtype.itemsize <= 4e9:
                assert same_array(obj[()], other[()]), f"{obj.name} differs"
                print(f"  ok {obj.name}: equal in full", flush=True)
            else:  # large non-frame data (none in the LeWM files): compare in slices
                step = max(1, int(1e9 // max(1, obj[0].nbytes)))
                for a in range(0, obj.shape[0], step):
                    assert same_array(obj[a:a + step], other[a:a + step]), f"{obj.name}[{a}:{a + step}] differs"
                print(f"  ok {obj.name}: equal in full", flush=True)
    print(f"check took {(time.time() - t0) / 60:.1f} min", flush=True)


def window_read_ms(path, name, n=300, span=20, stride=5, seed=1):
    """ms per training-like read (span frames, every stride-th kept), as data_fast.StridedHDF5Dataset does it."""
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        d = f[name]
        starts = rng.integers(0, d.shape[0] - span, n)
        per_frame = d.chunks is None or d.chunks[0] < stride
        t = time.perf_counter()
        for a in starts:
            a = int(a)
            np.stack([d[i] for i in range(a, a + span, stride)]) if per_frame else d[a:a + span][::stride]
        return 1e3 * (time.perf_counter() - t) / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
    p.add_argument("--clevel", type=int, default=3)
    p.add_argument("--swap", action="store_true", help="after a passing check, put the new file at the source path")
    p.add_argument("--verify-only", metavar="OUT", help="only check OUT against src")
    a = p.parse_args()
    src = os.path.abspath(a.src)

    if a.verify_only:
        verify(src, a.verify_only, a.workers)
        print("check passed")
        return
    with h5py.File(src, "r") as f:
        todo = frame_datasets(f)
        for k in todo:
            print(f"{src}: {k} {f[k].shape} chunks={f[k].chunks} filters={list(f[k]._filters)}")
    if not todo:
        print(f"{src}: every frame dataset already has one frame per chunk; nothing to do")
        return
    tmp = src + ".rechunk.tmp"
    if os.path.exists(tmp):
        os.remove(tmp)  # a previous, unfinished attempt
    print(f"rechunking with {a.workers} processes, Zstd level {a.clevel} -> {tmp}", flush=True)
    rechunk(src, tmp, a.workers, a.clevel)
    print("checking the new file against the source ...", flush=True)
    verify(src, tmp, a.workers)
    print("check passed")
    for k in todo:
        print(f"  training-like read of {k}: {window_read_ms(src, k):.2f} ms/sample -> "
              f"{window_read_ms(tmp, k):.2f} ms/sample (one process, cold chunk cache)", flush=True)

    if not a.swap:
        print(f"not swapped (no --swap): new file left at {tmp}")
        return
    with h5py.File(src, "r") as f:
        backup = f"{src}.chunk{f[todo[0]].chunks[0]}"
    if os.path.exists(backup):
        sys.exit(f"ERROR: {backup} already exists; move it away, then rerun with --swap (the new file is at {tmp})")
    os.rename(src, backup)
    os.rename(tmp, src)
    print(f"swapped: {src} now has one frame per chunk; the original is {backup} (delete it once a run looks right)")


if __name__ == "__main__":
    main()
