"""A second window with an original stack, untouched: every slice, every
channel, full resolution, in its own orientation.

The ROI outlines are carried into the stack. In each slice they are drawn
where the ROI's depth line crosses it: bright where the slice is close to the
functional plane, faint further away, up to the depth range of the session.
"""

import napari
import numpy as np
from skimage.measure import find_contours

from .tiff import OmeTiff

COLOURS = ("magenta", "gray", "cyan", "yellow", "blue", "red")
NEAR_UM = 6.0
YELLOW, FAINT = (1, 1, 0, 1), (1, 1, 0, 0.25)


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
        self.sel: int | None = None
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
        # line segments: all ROIs can be redrawn at once in every slice, which
        # is too slow with a polygon each
        self.rois = self.v.add_vectors(
            np.zeros((1, 2, 2)),
            name="ROIs",
            edge_width=0.8,
            vector_style="line",
        )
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
        self.ids, points, self.next = [], [], []
        for i, p in outlines(self.s.labels).items():
            start = sum(map(len, points))
            points.append(p)
            self.ids.append(np.full(len(p), i))
            self.next.append(start + np.roll(np.arange(len(p)), -1))
        self.ids, self.next = (
            np.concatenate(self.ids),
            np.concatenate(self.next),
        )
        self.count = np.maximum(np.bincount(self.ids), 1)
        p = np.concatenate(points)
        d = self.s.depths[[0, -1]]
        self.ends = [self._um(np.c_[np.full(len(p), k), p]) for k in d]

    def outlines_at(self, z_um):
        """(row, col) of every outline point in the slice at z_um, and its
        depth from the functional plane."""
        a, b = self.ends
        f = (z_um - a[:, 0]) / (b[:, 0] - a[:, 0])
        d = self.s.depths
        return (a + f[:, None] * (b - a))[:, 1:], d[0] + f * (d[-1] - d[0])

    def _draw(self, *_):
        p, depth = self.outlines_at(self.v.dims.point[0])
        depth = (np.bincount(self.ids, depth) / self.count)[self.ids]
        on = (depth >= self.s.depths[0]) & (depth <= self.s.depths[-1])
        colour = np.where(np.abs(depth)[:, None] <= NEAR_UM, YELLOW, FAINT)
        colour[self.ids == self.sel] = 1
        self.rois.visible = bool(on.any())
        if on.any():
            # start and direction of each segment
            v = np.stack([p, p[self.next] - p], 1)[on]
            self.rois.data = v
            self.rois.edge_color = colour[on]
        self.shown = set(self.ids[on].tolist())

    def go_to(self, roi, centre, cell=None):
        """Show ROI number roi. centre: (row, col) in the plane. cell: its
        tagged cell, (depth, row, col) in the plane."""
        moved = roi != self.sel
        self.sel = roi
        at = self._um([0, *centre] if cell is None else cell)[0]
        self.cell.data = at[None] if cell is not None else np.zeros((0, 3))
        self.cell.selected_data = set()
        if moved or cell is not None:
            self.v.dims.set_point(0, at[0])
            self.v.scene.camera.center = tuple(at)
            self.v.scene.camera.zoom = max(self.v.scene.camera.zoom, 5)
        self._draw()
