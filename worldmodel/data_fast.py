"""A faster read of the same samples from stable_worldmodel's HDF5Dataset.

stable_worldmodel 0.1.1's `HDF5Dataset._load_slice` reads every frame of a window, num_steps * frameskip of them
(20 at LeWM's 4 x 5), and only then keeps every frameskip-th one. The pixels are stored compressed, one chunk per
frame, so each sample decompresses 20 frames to use 4: on TwoRoom that read was ~4 ms of the ~5.5 ms a DataLoader
worker spends per sample (timing_outs/bench-loader-28843114.out). `StridedHDF5Dataset` reads only the frames it
keeps, one h5py read per frame, which returns the identical array.

Not h5py's own strided slice `ds[a:b:step]` (nor a list of indices): HDF5 serves those through a generic
hyperslab selection that was ~13x SLOWER than the full read on a per-frame-chunked gzip file (19 ms against 1.5 ms
per sample), whereas 4 single-frame reads took 0.34 ms (no chunk cache, as on a dataset far larger than it).
Small columns (actions, proprioception, indices) are read as the library reads them; cached columns are numpy
arrays, where the strided slice is free. The method is the library's `_load_slice` except for the pixel read.
bench_loader.py checks the two against each other on real data (`torch.equal` on every key of 200 samples).
"""
import h5py
import numpy as np
import torch
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset


class StridedHDF5Dataset(HDF5Dataset):
    def _load_slice(self, ep_idx: int, start: int, end: int) -> dict:
        self._open()
        g_start, g_end = (
            self.offsets[ep_idx] + start,
            self.offsets[ep_idx] + end,
        )
        steps = {}
        for col in self._keys:
            src = self._cache if col in self._cache else self.h5_file
            if col == 'action':
                data = src[col][g_start:g_end]
            elif isinstance(src[col], h5py.Dataset) and src[col].ndim >= 3:  # frames: read only the ones kept
                data = np.stack([src[col][i] for i in range(g_start, g_end, self.frameskip)])
            else:  # as the library: small h5 columns read whole then strided, cached numpy arrays strided (a view)
                data = src[col][g_start:g_end][:: self.frameskip]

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
