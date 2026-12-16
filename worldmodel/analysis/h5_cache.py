"""Read a large HDF5 dataset on a shared file system once, in parallel, and keep what the analyses need as plain files.

Why: on Rorqual's scratch, reading one small column of cube_single_expert.h5 (2 010 000 rows, 2010 uncompressed
chunks of 1000 rows scattered through the 102 GB file between the frame chunks) took anywhere from 88 s to 5120 s
(results/cube_probe_logs). The time does not depend on the column's width: every chunk is a separate small read
that waits on the file system, 0.05-2.5 s each depending on the cluster's load. Two fixes:
  - the reads that have to happen are issued from many processes at once, so their waits overlap;
  - what was read is kept under <cache_dir>/<h5 stem>/ as .npy files, read in one sequential pass afterwards
    (seconds), and checked against the h5's size and modification time (a rewritten h5 invalidates it).

  cached_columns(h5, keys, cache_dir, workers)   whole columns as [N, d] arrays (their own dtype)
  cached_frames(h5, groups, cache_dir, workers)  the frames of given rows, uint8 [n, H, W, 3], sorted unique rows

Files are written to a temporary name and renamed, so concurrent jobs never see a partial file.

  python analysis/h5_cache.py --h5 $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5 --probe-defaults
builds the columns cube_probe.py and cube_policy_check.py read, and the frames of cube_probe.py's default windows.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (compression filters of the dataset)
import numpy as np

CHUNK_CACHE = dict(rdcc_nbytes=256 * 1024 ** 2, rdcc_nslots=100003)  # holds a few 100-frame chunks (~15 MB each)


def default_workers():
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 4)


def default_cache_dir():
    return os.path.join(os.environ.get("STABLEWM_HOME", "."), "cache")


def fingerprint(h5):
    st = os.stat(h5)
    return dict(path=str(Path(h5).resolve()), size=st.st_size, mtime_ns=st.st_mtime_ns)


def _dir(h5, cache_dir):
    d = Path(cache_dir) / Path(h5).stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(path, arr):
    """np.save to a temporary name in the same folder, then rename: readers never see a partial file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def _pool(workers):
    """Worker processes. fork on Linux: workers start at once, without re-importing the calling script (torch and
    all); the h5 is never open in the parent while the pool starts. spawn elsewhere (fork is unsafe on macOS)."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork" if sys.platform == "linux" else "spawn"))


# ------------------------------------------------------------------------------------------------------ columns
def _read_range(task):
    h5, key, a, b = task
    with h5py.File(h5, "r") as f:
        return f[key][a:b]


def read_columns(h5, keys, workers):
    """Whole columns, each split into `workers` row ranges (aligned to its chunks) read by parallel processes."""
    with h5py.File(h5, "r") as f:
        info = {k: (len(f[k]), (f[k].chunks or (len(f[k]),))[0]) for k in keys}
    out = {}
    with _pool(workers) as ex:
        for k in keys:
            t = time.time()
            n, ch = info[k]
            step = max(ch, -(-n // (workers * ch)) * ch)  # rows per task: a multiple of the chunk, ~workers tasks
            parts = list(ex.map(_read_range, [(h5, k, a, min(a + step, n)) for a in range(0, n, step)]))
            v = np.concatenate(parts)
            out[k] = v.reshape(len(v), -1) if v.ndim != 1 else v
            print(f"  read {k} {out[k].shape} from the h5 ({len(parts)} parallel reads, chunks of {ch} rows) in "
                  f"{time.time() - t:.1f}s", flush=True)
    return out


def cached_columns(h5, keys, cache_dir=None, workers=None, use_cache=True):
    """Columns `keys` (those the h5 has) as arrays: from the cache where it matches the h5, else read and cached."""
    workers = workers or default_workers()
    with h5py.File(h5, "r") as f:
        have = [k for k in keys if k in f]
    if len(have) < len(keys):
        print(f"  (not in the h5, skipped: {', '.join(k for k in keys if k not in have)})", flush=True)
    if not use_cache:
        return read_columns(h5, have, workers)
    d = _dir(h5, cache_dir or default_cache_dir())
    fp = fingerprint(h5)
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get("fingerprint") != fp:
        meta = dict(fingerprint=fp, columns={})
    out, missing = {}, []
    for k in have:
        p = d / f"{k}.npy"
        if k in meta["columns"] and p.exists():
            try:
                v = np.load(p)
                if list(v.shape) == meta["columns"][k]:
                    out[k] = v
                    continue
            except (ValueError, OSError):
                pass
        missing.append(k)
    t = time.time()
    if out:
        print(f"  {len(out)} columns from the cache {d} in {time.time() - t:.1f}s", flush=True)
    if missing:
        new = read_columns(h5, missing, workers)
        for k, v in new.items():
            _save(d / f"{k}.npy", v)
            out[k] = v
        # merge with what another job may have added meanwhile, then rename into place
        cur = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        cols = cur.get("columns", {}) if cur.get("fingerprint") == fp else {}
        cols.update({k: list(v.shape) for k, v in out.items()})
        tmp = meta_path.with_name(f".meta.json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(dict(fingerprint=fp, columns=cols), indent=1))
        os.replace(tmp, meta_path)
        print(f"  cached {len(new)} columns in {d}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------- frames
def _read_frames(task):
    """Frames of a block of windows, one frame at a time through a chunk cache (each chunk decompressed once).
    A list or strided selection on chunks of many compressed frames costs ~20x more."""
    h5, idx = task
    with h5py.File(h5, "r", **CHUNK_CACHE) as f:
        px = f["pixels"]
        return np.stack([px[int(j)] for j in idx])


def read_frames(h5, groups, workers):
    """Frames of the rows in `groups` (a list of row arrays, one per window, in file order), as (rows, frames) with
    rows sorted and unique. Windows are split into contiguous blocks, one per task, so a chunk shared by neighbouring
    windows is read by one worker."""
    t = time.time()
    blocks = np.array_split(np.arange(len(groups)), min(len(groups), workers * 4))
    tasks = []
    for b in blocks:
        if len(b):
            tasks.append((h5, np.unique(np.concatenate([groups[i] for i in b]))))
    with _pool(workers) as ex:
        parts = list(ex.map(_read_frames, tasks))
    rows = np.concatenate([idx for _, idx in tasks])
    frames = np.concatenate(parts)
    rows, first = np.unique(rows, return_index=True)  # a row in two blocks: the frames are identical
    print(f"  read {len(rows)} frames from the h5 ({len(tasks)} parallel reads) in {time.time() - t:.1f}s", flush=True)
    return rows, frames[first]


def cached_frames(h5, groups, cache_dir=None, workers=None, use_cache=True):
    """(rows, frames): the sorted unique rows of `groups` and their frames, from the cache if it has this row set."""
    workers = workers or default_workers()
    rows = np.unique(np.concatenate(groups))
    if not use_cache:
        return read_frames(h5, groups, workers)
    d = _dir(h5, cache_dir or default_cache_dir())
    key = hashlib.sha1(rows.astype(np.int64).tobytes() + json.dumps(fingerprint(h5), sort_keys=True).encode()).hexdigest()[:16]
    p = d / f"frames_{key}.npy"
    if p.exists():
        t = time.time()
        try:
            frames = np.load(p)
            if len(frames) == len(rows):
                print(f"  {len(rows)} frames from the cache {p} in {time.time() - t:.1f}s", flush=True)
                return rows, frames
        except (ValueError, OSError):
            pass
    got, frames = read_frames(h5, groups, workers)
    assert np.array_equal(got, rows)
    _save(p, frames)
    print(f"  cached the frames in {p}", flush=True)
    return rows, frames


# --------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", default=os.path.join(os.environ.get("STABLEWM_HOME", "."), "datasets", "ogbench",
                                                 "cube_single_expert.h5"))
    ap.add_argument("--cache-dir", default=None, help="default $STABLEWM_HOME/cache")
    ap.add_argument("--workers", type=int, default=None, help="parallel readers (default: the job's CPUs)")
    ap.add_argument("--columns", nargs="*", default=None, help="columns to cache (default: those of --probe-defaults)")
    ap.add_argument("--probe-defaults", action="store_true",
                    help="also cache the frames of cube_probe.py's default windows (500 windows, 200 lag windows, seed 0)")
    a = ap.parse_args()
    t0 = time.time()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cube_policy_check
    import cube_probe
    keys = a.columns if a.columns is not None else sorted(set(cube_probe.COLUMNS) | set(cube_policy_check.COLUMNS))
    cached_columns(a.h5, keys, a.cache_dir, a.workers)
    if a.probe_defaults:
        cube_probe.load(a.h5, 500, 0, 200, cache_dir=a.cache_dir, workers=a.workers)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
