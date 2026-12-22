"""Candidate cells: nuclei, scored by the marker in the ring around them.

A blob detector on the marker itself does poorly: the label is often
ring-shaped, so its peaks sit on cell edges.
"""

import numpy as np
from scipy import ndimage as ndi


def _planes(f, n):
    return np.stack([f(i) for i in range(n)])


def find_candidates(nuclei, marker, px_um, step_um, seed=0):
    """nuclei, marker: (depth, row, col) images on the same grid, px_um per
    pixel and step_um per plane. -> (indices (n, 3), score, positive): score
    is ring brightness over local background; positive = above the 75th
    percentile of random places."""
    nz, ny, nx = nuclei.shape
    log = np.log1p(nuclei.astype(np.float32))
    marker = marker.astype(np.float32)
    dog = _planes(
        lambda i: (
            ndi.gaussian_filter(log[i], 2.2 / px_um)
            - ndi.gaussian_filter(log[i], 7 / px_um)
        ),
        nz,
    )
    dog = ndi.gaussian_filter1d(dog, 2.4 / step_um, 0)
    size = (int(8 / step_um) | 1, *(int(7 / px_um) | 1,) * 2)
    noise = 1.4826 * np.median(np.abs(dog - np.median(dog)))
    peak = (dog == ndi.maximum_filter(dog, size)) & (dog > 4 * noise)
    at = np.argwhere(peak)
    m = int(np.ceil(6.5 / px_um)) + 1
    edge = m + 4
    inside = (at[:, 1:] > edge) & (at[:, 1:] < np.array([ny, nx]) - edge)
    at = at[inside.all(1)]

    r = np.hypot(*np.mgrid[-m : m + 1, -m : m + 1]) * px_um
    ring = (r > 3) & (r < 6.5)

    def background(i):
        k = max(1, round(3.6 / px_um))
        low = ndi.percentile_filter(marker[i, ::k, ::k], 30, size=17)
        big = ndi.zoom(low, k, order=1)
        pad = [(0, max(0, n - s)) for n, s in zip((ny, nx), big.shape)]
        return np.pad(big, pad, mode="edge")[:ny, :nx]

    back = np.maximum(_planes(background, nz), 1e-6)

    def score(points):
        return np.array(
            [
                marker[z, y - m : y + m + 1, x - m : x + m + 1][ring].mean()
                / back[z, y, x]
                for z, y, x in points
            ]
        )

    if not len(at):
        return at, np.zeros(0), np.zeros(0, bool)
    rng = np.random.default_rng(seed)
    random = np.c_[
        at[:, 0],
        rng.integers(edge, ny - edge, len(at)),
        rng.integers(edge, nx - edge, len(at)),
    ]
    s = score(at)
    return at, s, s > np.percentile(score(random), 75)
