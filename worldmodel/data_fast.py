"""A faster read of the same samples from stable_worldmodel's HDF5Dataset.

stable_worldmodel 0.1.1's `HDF5Dataset._load_slice` reads every frame of a window, num_steps * frameskip of them
(20 at LeWM's 4 x 5), and only then keeps every frameskip-th one. What that costs depends on how the frames are
chunked in the file:
- The released LeWM datasets store 100 frames per compressed chunk (TwoRoom: chunks=(100, 224, 224, 3), Blosc;
  timing_outs/bench-loader-28846370.out). Any read of a frame decompresses its whole 15 MB chunk, so a sample costs
  one or two chunk decompressions (~4 ms on TwoRoom) however it is read; nothing here can make that cheaper.
  scripts/rechunk_h5.py rewrites such a file with one frame per chunk (identical frames).
- With one frame per chunk (rechunked files, and Scene, written by collect.py) reading only the kept frames
  decompresses 4 frames instead of 20: ~0.2 ms against ~1.2 ms per sample (TwoRoom-like synthetic file).

So `StridedHDF5Dataset` reads only the kept frames, one h5py read per frame, when the frames are chunked finer than
frameskip, and reads as the library does otherwise; either way it returns the identical array. It keeps one h5py
dataset handle per column (h5py opens a dataset, with an empty chunk cache, each time `file[col]` is evaluated:
reading 4 frames through 4 fresh handles decompressed a 100-frame chunk up to 4 times, a 3x slowdown).

Not h5py's own strided slice `ds[a:b:step]` (nor a list of indices): HDF5 serves those through a generic
hyperslab selection that was ~13x SLOWER than the full read on a per-frame-chunked file (19 ms against 1.5 ms).
Cached columns are numpy arrays, where the strided slice is free. Apart from the frame read the method is the
library's `_load_slice`. bench_loader.py checks the two against each other on real data (every key, 200 samples).
"""
import h5py
import numpy as np
import torch
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset


class StridedHDF5Dataset(HDF5Dataset):
    def _handle(self, col):
        """(h5py dataset, read only the kept frames?) for an uncached column; opened once per open file."""
        if self.__dict__.get('_dsets_of') is not self.h5_file:
            self._dsets, self._dsets_of = {}, self.h5_file
        if col not in self._dsets:
            d = self.h5_file[col]
            per_frame = (isinstance(d, h5py.Dataset) and d.ndim >= 3
                         and (d.chunks is None or d.chunks[0] < self.frameskip))
            self._dsets[col] = (d, per_frame)
        return self._dsets[col]

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        state.pop('_dsets', None)
        state.pop('_dsets_of', None)
        return state

    def _load_slice(self, ep_idx: int, start: int, end: int) -> dict:
        self._open()
        g_start, g_end = (
            self.offsets[ep_idx] + start,
            self.offsets[ep_idx] + end,
        )
        steps = {}
        for col in self._keys:
            if col in self._cache:
                src, per_frame = self._cache[col], False
            else:
                src, per_frame = self._handle(col)
            if col == 'action':
                data = src[g_start:g_end]
            elif per_frame:  # frames chunked finer than frameskip: read only the ones kept
                data = np.stack([src[i] for i in range(g_start, g_end, self.frameskip)])
            else:  # as the library: read the window, keep every frameskip-th row (a view for cached arrays)
                data = src[g_start:g_end][:: self.frameskip]

            if data.dtype == np.object_ or data.dtype.kind in ('S', 'U'):
                val = data[0] if len(data) > 0 else b''
                steps[col] = val.decode() if isinstance(val, bytes) else val
            else:
                steps[col] = torch.from_numpy(data)
                if data.ndim == 4 and data.shape[-1] in (1, 3):
                    steps[col] = steps[col].permute(0, 3, 1, 2)

        return self.transform(steps) if self.transform else steps


def fast_dataset(ds, enabled=True):
    """Switch a stock HDF5Dataset to the strided read in place (same object, same state); anything else unchanged."""
    if enabled and type(ds) is HDF5Dataset:
        ds.__class__ = StridedHDF5Dataset
    return ds
