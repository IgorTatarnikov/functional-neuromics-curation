"""A curation session: everything the window needs, in one folder.

``session.json`` (tiles, sources, scale) and ``data.npz`` (images flattened
onto the functional plane). ``tags.csv`` and ``drawn_rois.json`` are written
next to them by the window.

Plane coordinates are (depth, row, col): depth in um from the functional
plane, + = deeper; row and col in pixels of the reference image.
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

VERSION = 1


class Session:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "session.json").read_text())
        if self.meta["version"] != VERSION:
            raise ValueError(
                f"session version {self.meta['version']}, expected {VERSION}:"
                " build it again"
            )
        with np.load(self.folder / "data.npz", allow_pickle=False) as z:
            self.arrays = {k: z[k] for k in z.files}
        a = self.arrays
        self.title = self.meta["title"]
        self.px_um = float(self.meta["px_um"])
        self.upsample = int(self.meta["upsample"])
        self.tiles = self.meta["tiles"]
        self.depths = a["depth_um"]
        self.step = float(self.depths[1] - self.depths[0])
        self.labels = a["accepted"] if "accepted" in a else a["labels"]
        self.marker = self.meta["marker"]
        self.originals = self.meta.get("originals", {})
        self.candidate_source = self.meta["candidate_source"]

    @classmethod
    def find(cls, folder):
        folder = Path(folder)
        for f in (folder, folder / "curation"):
            if (f / "session.json").exists():
                return cls(f)
        raise FileNotFoundError(
            f"no session.json in {folder} or {folder / 'curation'}"
        )

    def original_files(self, source, folder=None):
        """(entry, path) of the source's original files that exist: where the
        session says, or by name in folder."""
        found = []
        for e in self.originals.get(source, []):
            p = self.folder / e["path"]
            if folder is not None:
                p = Path(folder) / Path(e["path"]).name
            if p.exists():
                found.append((e, p))
        return found

    def image(self, name):
        return self.arrays[f"image_{name}"]

    def to_source(self, points, source):
        """Plane coordinates -> (z, row, col) in the source's raw file."""
        p = np.atleast_2d(np.asarray(points, float))
        first, step = self.meta["map_first_px"], self.meta["map_step_px"]
        at = np.stack(
            [
                (p[:, 0] - self.depths[0]) / self.step,
                (p[:, 1] - first) / step,
                (p[:, 2] - first) / step,
            ]
        )
        return np.stack(
            [
                map_coordinates(m, at, order=1, mode="nearest")
                for m in self.arrays[f"map_{source}"]
            ],
            1,
        )
