"""Read OME-TIFFs lazily, one channel at a time, with their pyramid."""

import numpy as np
import tifffile

TO_UM = {"µm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}


def _voxel_um(ome):
    """(z, y, x) um from the OME metadata; None if it is not given."""
    if not ome:
        return None
    image = tifffile.xml2dict(ome)["OME"]["Image"]
    pixels = (image[0] if isinstance(image, list) else image)["Pixels"]
    out = []
    for a in "ZYX":
        size = pixels.get(f"PhysicalSize{a}")
        unit = pixels.get(f"PhysicalSize{a}Unit", "µm").replace("μ", "µ")
        if size is None or unit not in TO_UM:
            return None
        out.append(float(size) * TO_UM[unit])
    return tuple(out)


class OmeTiff:
    """levels: (z, row, col) dask arrays, full resolution first. voxel_um:
    (z, row, col), or None if the file does not say. Slicing reads level 0."""

    def __init__(self, path, channel=0):
        import dask.array as da
        import zarr

        with tifffile.TiffFile(path) as t:
            axes = t.series[0].axes
            self.voxel_um = _voxel_um(t.ome_metadata)
        z = zarr.open(tifffile.imread(path, aszarr=True), mode="r")
        if isinstance(z, zarr.Group):
            arrays = [z[k] for k in sorted(z.array_keys(), key=int)]
        else:
            arrays = [z]
        self.levels = [
            self._zyx(da.from_zarr(a), axes, channel, path) for a in arrays
        ]
        self.shape, self.dtype = self.levels[0].shape, self.levels[0].dtype

    @staticmethod
    def _zyx(a, axes, channel, path):
        if "Z" not in axes:  # plain TIFFs do not name the slice axis
            axes = axes.replace("Q", "Z").replace("I", "Z")
        if axes.replace("C", "").strip("TZ") != "YX":
            raise ValueError(f"{path}: cannot read axes {axes}")
        n = a.shape[axes.index("C")] if "C" in axes else 1
        if not 0 <= channel < n:
            raise ValueError(f"{path} has {n} channels, asked for {channel}")
        if "T" in axes and a.shape[axes.index("T")] > 1:
            raise ValueError(f"{path} is a time series")
        a = a[tuple({"C": channel, "T": 0}.get(k, slice(None)) for k in axes)]
        return a if "Z" in axes else a[None]

    def __getitem__(self, key):
        return np.asarray(self.levels[0][key])
