"""A second window with an original stack, untouched: every slice, every
channel, full resolution, in its own orientation.

The ROI outlines are carried into the stack. In each slice they are drawn
where the ROI's depth line crosses it, up to the depth range of the session.
"""

import napari
import numpy as np
from skimage.measure import find_contours

from .tiff import OmeTiff

COLOURS = ("magenta", "gray", "cyan", "yellow", "blue", "red")
NEIGHBOUR_UM = 120.0


def outlines(labels):
    """{label: outline (row, col)} of the largest piece of each ROI."""
    out = {}
    padded = np.pad(labels, 1)
    for i in np.unique(labels)[1:]:
        at = np.argwhere(padded == i)
        lo, hi = at.min(0) - 1, at.max(0) + 2
        box = padded[lo[0] : hi[0], lo[1] : hi[1]] == i
        longest = max(find_contours(box.astype(float), 0.5), key=len)
        out[int(i)] = longest[:-1] + lo - 1
    return out


class OriginalWindow:
    def __init__(self, session, source, files, closed=lambda: None):
        """files: Session.original_files(source). closed: called when the
        user closes the window."""
        self.s, self.source, self.closed = session, source, closed
        self.sel, self.near = None, []
        self.v = napari.Viewer(title=f"{session.title}: original {source}")
        first = files[0][0]
        # world um = raw index * raw_um, so points in raw indices fit
        self.raw_um = np.divide(first["voxel_um"], first["step"])
        # the marker first and green, as in the overlay tile
        files = sorted(files, key=lambda f: f[0]["name"] != session.marker)
        green = files[0][0]["name"] == session.marker
        colours = ("green",) * green + COLOURS
        for n, (e, path) in enumerate(files):
            t = OmeTiff(path, e["channel"])
            small = np.asarray(t.levels[-1])
            lo, hi = np.percentile(small[small > 0], (2, 99.8)).tolist()
            many = len(t.levels) > 1
            self.v.add_image(
                t.levels if many else t.levels[0],
                multiscale=many,
                name=e["name"],
                scale=e["voxel_um"],
                translate=np.multiply(e["origin"], self.raw_um),
                contrast_limits=(lo, max(hi, lo + 1)),
                colormap=colours[n % len(colours)],
                blending="additive",
                visible=n < 2,
            )
        self.v.dims.axis_labels = ("z", "row", "col")
        self._lines()
        self.shapes = self.v.add_shapes(None, ndim=2, name="ROIs")
        self.cell = self.v.add_points(
            np.zeros((0, 3)),
            name="tagged cell",
            size=6,
            face_color="transparent",
            border_color="lime",
            border_width=0.12,
            out_of_slice_display=True,
        )
        self.v.dims.events.current_step.connect(self._draw)
        self.v.window._qt_window.destroyed.connect(self._gone)

    def _gone(self, *_):
        closed, self.closed = self.closed, lambda: None
        closed()

    def close(self):
        self.closed = lambda: None
        try:
            self.v.close()
        except RuntimeError:  # already deleted by Qt
            pass

    def _um(self, points):
        return self.s.to_source(points, self.source) * self.raw_um

    def _lines(self):
        """Every outline point at the top and bottom of the session depth."""
        self.lines, self.middle = {}, {}
        ends = self.s.depths[0], self.s.depths[-1]
        for i, p in outlines(self.s.labels).items():
            self.lines[i] = [
                self._um(np.c_[np.full(len(p), d), p]) for d in ends
            ]
            self.middle[i] = self._um([0, *p.mean(0)])[0]

    def outline_at(self, i, z_um):
        """ROI i in the slice at z_um, or None beyond the session's depth."""
        a, b = self.lines[i]
        f = (z_um - a[:, 0]) / (b[:, 0] - a[:, 0])
        if not 0 <= f.mean() <= 1:
            return None
        return (a + f[:, None] * (b - a))[:, 1:]

    def _draw(self, *_):
        z = self.v.dims.point[0]
        shown = {i: self.outline_at(i, z) for i in self.near}
        shown = {i: p for i, p in shown.items() if p is not None}
        self.shapes.data = []
        if shown:
            white = ["white" if i == self.sel else "yellow" for i in shown]
            self.shapes.add(
                list(shown.values()),
                shape_type="polygon",
                edge_color=white,
                face_color="transparent",
                edge_width=0.6,
            )
        self.shapes.selected_data = set()

    def go_to(self, roi, centre, cell=None):
        """Show ROI number roi. centre: (row, col) in the plane. cell: its
        tagged cell, (depth, row, col) in the plane."""
        moved = roi != self.sel
        self.sel = roi
        at = self._um([0, *centre] if cell is None else cell)[0]
        self.cell.data = at[None] if cell is not None else np.zeros((0, 3))
        self.cell.selected_data = set()
        self.near = [
            i
            for i, m in self.middle.items()
            if np.linalg.norm(m - self.middle[roi]) < NEIGHBOUR_UM
        ]
        if moved or cell is not None:
            self.v.dims.set_point(0, at[0])
            self.v.scene.camera.center = tuple(at)
            self.v.scene.camera.zoom = max(self.v.scene.camera.zoom, 5)
        self._draw()
