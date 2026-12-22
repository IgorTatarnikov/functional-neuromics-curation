"""The curation window: tag each in-vivo ROI with its ex-vivo cell.

The ex-vivo data is flattened onto the functional plane, so all ROIs are
visible at once; depth is um above (-) or below (+) that plane. The ex-vivo
tiles show a max projection over depth +- half-thickness.

    click          tag the cell under the cursor for the selected ROI (snaps
                   to a nucleus within 4 um, else uses the exact point)
    shift+click    select the ROI under the cursor
    1-5            tag the numbered candidate
    N / B          next / previous ROI
    G              next ROI without a decision
    X              no matching cell
    O              cannot tell / out of view
    U              toggle sure / unsure
    C              clear
    , / .          depth up / down one plane
    T              cycle projection thickness
    H              hide / show the masks
    R              hidden channels (e.g. a red label): overlay, alone, off
    V              open / close the original stack at the selected ROI
    D              draw a new ROI freehand on the channel under "Draw on"
    Esc            cancel drawing

Tags are saved to tags.csv and drawn ROIs to drawn_rois.json after every
change, and reloaded next time. Drawn ROIs are pink, and faded when drawn
outside the current projection.
"""

from pathlib import Path

import napari
import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHeaderView,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from scipy import ndimage as ndi

from .originals import OriginalWindow
from .store import Drawn, Tags, polygon_area

SNAP_UM, RADIUS_UM = 4.0, 20.0
PINK = (1, 0.37, 0.82)
COLOUR = {
    "": "yellow",
    "matched": "lime",
    "no_cell": "red",
    "cannot_tell": "orange",
}


def even_out(image, k):
    """image with uneven brightness and contrast removed, for display. The
    surroundings (about 15 reference pixels, k fine ones each) are measured
    on a coarse copy, which is much faster."""
    v = np.log(image.astype(np.float32) + 1)

    def around(a, sigma):
        big = ndi.zoom(ndi.gaussian_filter(a, sigma), k, order=1)
        return big[: v.shape[0], : v.shape[1]]

    v -= around(v[::k, ::k], 15)
    return v / np.sqrt(around(v[::k, ::k] ** 2, 30) + 1e-6)


class Curator:
    def __init__(self, session, out=None, originals=None):
        """out: folder for tags.csv and drawn_rois.json (default: the
        session's). originals: folder with the original OME-TIFFs (default:
        where the session says)."""
        self.s = s = session
        out = Path(out or s.folder)
        self.tags = Tags(out / "tags.csv")
        self.drawn = Drawn(out / "drawn_rois.json")
        self.um, self.up = s.px_um, s.upsample
        self.shape = np.array(s.labels.shape)
        self.ids = [int(i) for i in np.unique(s.labels)[1:]]
        centres = ndi.center_of_mass(s.labels > 0, s.labels, self.ids)
        self.centre = dict(zip(self.ids, np.array(centres)))
        self.halves = [k * s.step for k in (0, 1, 2, 3, 5, 8)]
        self.depth, self.half = 0.0, self.halves[3]
        self.sel, self.near = self.ids[0], []
        self.drawing, self.stroke = False, []
        self.stacks = {
            k: files
            for k in s.originals
            if (files := s.original_files(k, originals))
        }
        self.original: OriginalWindow | None = None
        used = [t.get("image") for t in s.tiles]
        used += [k for t in s.tiles for k in t.get("rgb", [])]
        self.extras = [t.get("hidden") for t in s.tiles]
        used += self.extras
        # napari's grid wants the same number of layers in every tile
        self.per_tile = 5 if any(self.extras) else 4
        self.images = sorted({k for k in used if k})
        self.v = napari.Viewer(title=s.title)
        self._add_layers()
        self._add_panel()
        self._bind()
        self.project()
        self.select(self.sel)
        self.refresh_drawn()

    # ---- display ----
    def _add_layers(self):
        first = -(self.up - 1) / 2 / self.up * self.um
        fine = dict(scale=(self.um / self.up,) * 2, translate=(first,) * 2)
        coarse = dict(scale=(self.um,) * 2)
        n = tuple(int(k) for k in self.shape * self.up)
        self.im, self.masks, self.shapes, self.pts = [], [], [], []
        self.hidden, self.extra_mode = [], 0
        for t in self.s.tiles:
            name = t["name"]
            if "rgb" in t:
                a = np.zeros((*n, 3), np.uint8)
                x = self.v.add_image(a, name=name, rgb=True, **fine)
            elif t["image"] is None:
                a = self.s.arrays["reference"]
                lim = np.percentile(a, (1, 99.7)).tolist()
                x = self.v.add_image(
                    a, name=name, contrast_limits=lim, **coarse
                )
            else:
                x = self.v.add_image(np.zeros(n, np.uint16), name=name, **fine)
            x.name_overlay.visible = True
            if any(self.extras):
                extra = t.get("hidden")
                self.hidden.append(
                    self.v.add_image(
                        np.zeros(n if extra else (1, 1), np.uint16),
                        name=f"{extra or 'no hidden channel'} | {name}",
                        colormap="red",
                        blending="additive",
                        visible=False,
                        **fine,
                    )
                )
            m = self.v.add_labels(
                self.s.labels.astype(np.int32),
                name=f"masks | {name}",
                opacity=0.9,
                **coarse,
            )
            m.contour = 1
            shapes = self.v.add_shapes(None, ndim=2, name=f"drawn | {name}")
            p = self.v.add_points(
                np.zeros((0, 2)),
                name=f"cells | {name}",
                size=5,
                face_color="transparent",
                border_color="cyan",
                border_width=0.15,
                features={"n": np.zeros(0, str)},
                text=dict(
                    string="{n}", color="cyan", size=11, anchor="upper_left"
                ),
            )
            self.im.append(x)
            self.masks.append(m)
            self.shapes.append(shapes)
            self.pts.append(p)
        rows = 1 if len(self.s.tiles) < 4 else 2
        self.columns = -(-len(self.s.tiles) // rows)
        g = self.v.canvas.grid
        g.shape, g.stride = (rows, self.columns), self.per_tile
        g.enabled = True

    def window(self):
        near = np.abs(self.s.depths - self.depth) <= self.half + 0.01
        return np.flatnonzero(near)

    def project(self):
        """Max projection of every channel over the current window. Contrast
        follows the projection: a thicker one has a brighter background."""
        w = self.window()
        shown, limits = {}, {}
        for k in self.images:
            a = self.s.image(k)[w[0] : w[-1] + 1].max(0)
            lo, hi = np.percentile(a[::7, ::7], (2, 99.8))
            shown[k], limits[k] = a, (float(lo), float(max(hi, lo + 1)))
        for t, x in zip(self.s.tiles, self.im):
            if "rgb" in t:
                rgb = np.zeros(x.data.shape, np.uint8)
                for c, k in enumerate(t["rgb"]):
                    if k:
                        lo, hi = limits[k]
                        v = np.clip((shown[k] - lo) / (hi - lo), 0, 1)
                        rgb[..., c] = v * 255
                x.data = rgb
            elif t["image"]:
                x.data = shown[t["image"]]
                x.contrast_limits = limits[t["image"]]
        even = {}
        for k, x in zip(self.extras, self.hidden):
            if k and self.extra_mode:
                if k not in even:
                    even[k] = even_out(shown[k], self.up)
                x.data = even[k]
                # over an image: bright parts only
                q = (50 if self.extra_mode == 1 else 2, 99.8)
                lo, hi = np.percentile(even[k][::7, ::7], q).tolist()
                x.contrast_limits = (lo, max(hi, lo + 1e-3))
        a, b = self.s.depths[w[0]], self.s.depths[w[-1]]
        self.info_depth.setText(
            f"depth {self.depth:+.0f} um, projection {a:+.0f} to {b:+.0f} um"
        )

    def refresh(self):
        self._refresh_masks()
        self._refresh_points()
        self._refresh_text()
        self._refresh_original()

    def _refresh_masks(self):
        c = {None: (0, 0, 0, 0), 0: (0, 0, 0, 0)}
        for i in self.ids:
            c[i] = COLOUR[self.tags.get(i, {}).get("status", "")]
        c[self.sel] = "white"
        cm = napari.utils.colormaps.DirectLabelColormap(color_dict=c)
        for m in self.masks:
            m.colormap = cm

    def _refresh_points(self):
        cand, y = self.s.arrays["cand"], self.centre[self.sel]
        r = np.hypot(*((cand[:, 1:] - y) * self.um).T)
        ok = self.s.arrays["cand_positive"] & (r < RADIUS_UM)
        ok = np.flatnonzero(ok & self._in_window(cand[:, 0]))
        self.near = ok[np.argsort(r[ok])][:5]
        xy = [cand[i, 1:] for i in self.near]
        text = [str(k + 1) for k in range(len(xy))]
        colour = ["cyan"] * len(xy)
        for t in self.tags.matched().values():
            xy.append([float(t["plane_row"]), float(t["plane_col"])])
            text.append("")
            colour.append("lime" if t["confidence"] == "sure" else "orange")
        for p in self.pts:
            p.data = np.array(xy, float).reshape(-1, 2) * self.um
            p.features = {"n": np.array(text, dtype=str)}
            if text:
                p.border_color = colour
                p.face_color = "transparent"
                p.size = 5
            p.selected_data = set()

    def _refresh_text(self):
        t = self.tags.get(self.sel, {})
        s = f"<b>ROI {self.sel}</b>: {t.get('status', 'no decision')}"
        if t.get("status") == "matched":
            cell = f"cell {t['cell_id']}" if t["cell_id"] != "" else "point"
            s += (
                f" ({t['confidence']}), {cell}, {t['lateral_offset_um']} um "
                f"lateral, {float(t['depth_um']):+.0f} um depth"
            )
            twins = ", ".join(map(str, self.tags.sharing(self.sel)))
            if twins:
                s += (
                    f"<br><font color='orange'>same cell as ROI {twins}</font>"
                )
        n = [x["status"] for x in self.tags.values()]
        s += (
            f"<br>{n.count('matched')} matched, {n.count('no_cell')} no cell, "
            f"{n.count('cannot_tell')} cannot tell, "
            f"{len(self.ids) - len(n)} to do"
        )
        offsets = [
            [
                (float(x["plane_row"]) - self.centre[i][0]) * self.um,
                (float(x["plane_col"]) - self.centre[i][1]) * self.um,
                float(x["depth_um"]),
            ]
            for i, x in self.tags.matched().items()
            if i in self.centre
        ]
        if len(offsets) >= 5:
            q = np.median(offsets, 0)
            s += (
                f"<br>median offset of matches: row {q[0]:+.1f}, "
                f"col {q[1]:+.1f}, depth {q[2]:+.1f} um"
            )
        self.info.setText(s)
        for k, i in enumerate(self.ids):
            t = self.tags.get(i, {})
            self.table.item(k, 1).setText(t.get("status", ""))
            self.table.item(k, 2).setText(t.get("confidence", ""))

    def _in_window(self, depth):
        return np.abs(depth - self.depth) <= self.half + self.s.step / 2

    # ---- decisions ----
    def decide(self, status):
        self.tags.decide(self.sel, status)
        self.refresh()

    def tag(self, depth, row, col, cell=""):
        source = self.s.candidate_source
        raw = self.s.to_source([depth, row, col], source)[0].round(1)
        off = np.hypot(*(np.array([row, col]) - self.centre[self.sel]))
        self.tags.decide(
            self.sel,
            "matched",
            cell_id=cell,
            depth_um=round(float(depth), 1),
            plane_row=round(float(row), 2),
            plane_col=round(float(col), 2),
            lateral_offset_um=round(float(off * self.um), 1),
            ex_source=source,
            **dict(zip(("ex_z", "ex_row", "ex_col"), raw.tolist())),
        )
        self.refresh()

    def tag_candidate(self, i):
        self.tag(*self.s.arrays["cand"][i], cell=int(i))

    def tag_number(self, k):
        if k < len(self.near):
            self.tag_candidate(self.near[k])

    def tag_point(self, world):
        y = np.asarray(world)[-2:] / self.um
        if np.any(y < 0) or np.any(y > self.shape - 1):
            return
        cand = self.s.arrays["cand"]
        r = np.hypot(*((cand[:, 1:] - y) * self.um).T)
        r[~self._in_window(cand[:, 0])] = np.inf
        if len(r) and r.min() <= SNAP_UM:
            return self.tag_candidate(int(r.argmin()))
        depth = self.depth
        if self.s.marker:  # the plane where the marker is brightest
            w = self.window()
            a, b = np.rint(y * self.up + (self.up - 1) / 2).astype(int)
            k = max(1, round(4 / self.um * self.up))
            box = self.s.image(self.s.marker)[
                w[0] : w[-1] + 1,
                max(a - k, 0) : a + k + 1,
                max(b - k, 0) : b + k + 1,
            ]
            depth = self.s.depths[w[int(box.mean((1, 2)).argmax())]]
        self.tag(depth, *y)

    def clear(self):
        self.tags.clear_roi(self.sel)
        self.refresh()

    def unsure(self):
        self.tags.toggle_sure(self.sel)
        self.refresh()

    # ---- original stack ----
    def _refresh_original(self):
        if self.original is not None:
            t = self.tags.get(self.sel, {})
            cell = None
            if t.get("status") == "matched":
                keys = ("depth_um", "plane_row", "plane_col")
                cell = [float(t[k]) for k in keys]
            self.original.go_to(self.sel, self.centre[self.sel], cell)

    def close_original(self):
        w, self.original = self.original, None
        if w is not None:
            w.close()

    def _original_closed(self):
        self.original = None

    def toggle_original(self):
        if self.original is not None:
            return self.close_original()
        if not self.stacks:
            self.v.status = "no original files found: see --originals"
            return
        k = self.stack.currentData()
        self.original = OriginalWindow(
            self.s, k, self.stacks[k], self._original_closed
        )
        self._refresh_original()

    def _stack_chosen(self):
        if self.original is not None:
            self.close_original()
            self.toggle_original()

    # ---- drawn ROIs ----
    def refresh_drawn(self):
        polys = [np.array(d["outline_plane"]) * self.um for d in self.drawn]
        reference = self.s.tiles[0]["name"]
        colour = [
            (*PINK, 1)
            if d["channel"] == reference or self._in_window(d["depth_um"])
            else (*PINK, 0.35)
            for d in self.drawn
        ]
        for x in self.shapes:
            x.data = []
            if polys:
                x.add(
                    polys,
                    shape_type="polygon",
                    edge_color=colour,
                    face_color="transparent",
                    edge_width=0.6,
                )
            x.selected_data = set()
        k = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItems(
            [
                f"{d['id']}  {d['channel']}  {d['depth_um']:+.0f} um"
                for d in self.drawn
            ]
        )
        self.list.setCurrentRow(min(k, len(self.drawn) - 1))
        self.list.blockSignals(False)

    def draw(self, on=None):
        self.drawing = not self.drawing if on is None else on
        self.stroke = []
        self.v.scene.camera.mouse_pan = not self.drawing
        tile = self.s.tiles[self.channel.currentIndex()]["name"]
        self.draw_button.setText(
            f"Drawing on {tile}: Esc cancels"
            if self.drawing
            else "Draw new ROI (D)"
        )
        if not self.drawing:
            self.refresh_drawn()

    def _preview(self):
        x = self.shapes[self.channel.currentIndex()]
        n = len(self.drawn)
        if len(x.data) > n:
            x.selected_data = set(range(n, len(x.data)))
            x.remove_selected()
        x.add(
            [np.array(self.stroke)],
            shape_type="path",
            edge_color="white",
            face_color="transparent",
            edge_width=0.6,
        )
        x.selected_data = set()

    def _finish(self):
        p = np.array(self.stroke)
        self.draw(False)
        area = polygon_area(p) if len(p) > 3 else 0
        if area < 4:
            self.v.status = "nothing added: draw around the cell, button down"
            return
        t = self.s.tiles[self.channel.currentIndex()]
        in_vivo = "rgb" not in t and t["image"] is None
        depth = 0.0 if in_vivo else self.depth
        y = np.clip(p / self.um, -0.5, self.shape - 0.5)
        raw = None
        if t["source"]:
            at = np.c_[np.full(len(y), depth), y]
            raw = self.s.to_source(at, t["source"]).round(2).tolist()
        self.drawn.add(
            channel=t["name"],
            source=t["source"],
            depth_um=depth,
            projection_half_um=0 if in_vivo else self.half,
            area_um2=round(float(area), 1),
            outline_plane=y.round(3).tolist(),
            outline_raw=raw,
        )
        self.refresh_drawn()
        self.list.blockSignals(True)  # select it without moving the view
        self.list.setCurrentRow(len(self.drawn) - 1)
        self.list.blockSignals(False)

    def show_drawn(self, k):
        if 0 <= k < len(self.drawn):
            d = self.drawn[k]
            y = np.mean(d["outline_plane"], 0) * self.um
            self.v.scene.camera.center = (0, *y)
            self.set_depth(d["depth_um"])

    def delete_drawn(self):
        k = self.list.currentRow()
        if 0 <= k < len(self.drawn):
            self.drawn.remove_at(k)
            self.refresh_drawn()

    # ---- navigation ----
    def select(self, i):
        self.sel = i
        camera = self.v.scene.camera
        camera.center = (0, *(self.centre[i] * self.um))
        camera.zoom = max(camera.zoom, 3)
        self.table.blockSignals(True)
        self.table.selectRow(self.ids.index(i))
        self.table.blockSignals(False)
        self.refresh()

    def step(self, k):
        n = self.ids.index(self.sel) + k
        self.select(self.ids[n % len(self.ids)])

    def next_to_do(self):
        a = self.ids.index(self.sel)
        for i in self.ids[a + 1 :] + self.ids[:a]:
            if i not in self.tags:
                return self.select(i)

    def _moved(self):
        self.project()
        self.refresh()
        self.refresh_drawn()

    def set_depth(self, z):
        k = int(np.abs(self.s.depths - z).argmin())
        self.depth = float(self.s.depths[k])
        self.slider.blockSignals(True)
        self.slider.setValue(k)
        self.slider.blockSignals(False)
        self._moved()

    def set_half(self, k):
        self.half = self.halves[k]
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(k)
        self.combo.blockSignals(False)
        self._moved()

    def hide(self):
        for m in self.masks:
            m.visible = not m.visible

    def toggle_hidden(self):
        """Off -> over the tile's image -> alone -> off."""
        self.extra_mode = mode = (self.extra_mode + 1) % 3
        for k, x, image in zip(self.extras, self.hidden, self.im):
            if k:
                x.visible = mode > 0
                x.colormap = "gray" if mode == 2 else "red"
                x.name_overlay.visible = mode == 2
                image.visible = mode < 2
        self.project()

    # ---- widgets, keys, mouse ----
    def _add_panel(self):
        w = QWidget()
        box = QVBoxLayout(w)
        self.info, self.info_depth = QLabel(), QLabel()
        self.info.setWordWrap(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, len(self.s.depths) - 1)
        self.slider.setValue(int(np.abs(self.s.depths).argmin()))
        self.slider.valueChanged.connect(
            lambda k: self.set_depth(self.s.depths[k])
        )
        self.combo = QComboBox()
        self.combo.addItems(
            [
                f"max projection +-{h:g} um" if h else "single plane"
                for h in self.halves
            ]
        )
        self.combo.setCurrentIndex(self.halves.index(self.half))
        self.combo.currentIndexChanged.connect(self.set_half)
        for x in (self.info, self.info_depth, self.slider, self.combo):
            box.addWidget(x)

        def button(text, f):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False: f())
            box.addWidget(b)
            return b

        button("No matching cell (X)", lambda: self.decide("no_cell"))
        button(
            "Cannot tell / out of view (O)",
            lambda: self.decide("cannot_tell"),
        )
        button("Sure / unsure (U)", self.unsure)
        button("Clear (C)", self.clear)
        button("Next to do (G)", self.next_to_do)
        if self.hidden:
            names = ", ".join(dict.fromkeys(k for k in self.extras if k))
            b = button(
                "Extra channels: overlay / alone / off (R)", self.toggle_hidden
            )
            b.setToolTip(names)

        t = self.table = QTableWidget(len(self.ids), 3)
        t.setHorizontalHeaderLabels(["ROI", "status", "confidence"])
        t.verticalHeader().hide()
        t.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for k, i in enumerate(self.ids):
            for c, s in enumerate((str(i), "", "")):
                t.setItem(k, c, QTableWidgetItem(s))
        t.itemSelectionChanged.connect(self._table_clicked)
        box.addWidget(t, 3)

        self.stack = QComboBox()
        for k in self.stacks:
            self.stack.addItem(f"Original: {k}", k)
        k = self.stack.findData(self.s.candidate_source)
        self.stack.setCurrentIndex(max(k, 0))
        self.stack.currentIndexChanged.connect(lambda _: self._stack_chosen())
        box.addWidget(self.stack)
        b = button("Open / close original stack (V)", self.toggle_original)
        if not self.stacks:
            self.stack.addItem("Original files not found")
            self.stack.setEnabled(False)
            b.setEnabled(False)

        self.channel = QComboBox()
        self.channel.addItems([f"Draw on: {t['name']}" for t in self.s.tiles])
        self.channel.setCurrentIndex(self._default_channel())
        self.channel.currentIndexChanged.connect(lambda _: self.draw(False))
        box.addWidget(self.channel)
        self.draw_button = button("Draw new ROI (D)", self.draw)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self.show_drawn)
        box.addWidget(self.list)
        button("Delete the selected drawn ROI", self.delete_drawn)
        self.v.window.add_dock_widget(w, name="curation", area="right")
        self.v.layers.selection.events.active.connect(self._follow_layer)

    def _default_channel(self):
        images = [t.get("image") for t in self.s.tiles]
        return images.index(self.s.marker) if self.s.marker in images else 0

    def _table_clicked(self):
        if self.table.currentRow() >= 0:
            self.select(self.ids[self.table.currentRow()])

    def _follow_layer(self, event):
        """Selecting a layer also chooses the channel to draw on."""
        if event.value in self.v.layers and not self.drawing:
            k = self.v.layers.index(event.value) // self.per_tile
            if k < len(self.s.tiles):
                self.channel.setCurrentIndex(k)

    def _bind(self):
        keys = {
            "n": lambda: self.step(1),
            "b": lambda: self.step(-1),
            "g": self.next_to_do,
            "x": lambda: self.decide("no_cell"),
            "o": lambda: self.decide("cannot_tell"),
            "u": self.unsure,
            "c": self.clear,
            ",": lambda: self.set_depth(self.depth - self.s.step),
            ".": lambda: self.set_depth(self.depth + self.s.step),
            "t": lambda: self.set_half(
                (self.halves.index(self.half) + 1) % len(self.halves)
            ),
            "h": self.hide,
            "r": self.toggle_hidden,
            "v": self.toggle_original,
            "d": self.draw,
            "Escape": lambda: self.draw(False),
        }
        for k in range(5):
            keys[str(k + 1)] = lambda k=k: self.tag_number(k)
        self.keys = keys
        # an active layer's own shortcuts would win over the viewer's
        for target in (self.v, *self.v.layers):
            for key, f in keys.items():
                target.bind_key(key, lambda _, f=f: f(), overwrite=True)
        # no stray second window keeping the program running
        self.v.window._qt_window.destroyed.connect(
            lambda *_: self.close_original()
        )
        self.v.mouse_drag_callbacks.append(self._mouse)

    def _mouse(self, viewer, event):
        if event.button != 1:
            return
        if self.drawing:
            yield from self._draw_stroke(event)
            return
        start, moved = np.array(event.pos), False
        yield
        while event.type == "mouse_move":
            moved |= np.abs(np.array(event.pos) - start).max() > 4
            yield
        if moved:
            return
        if "Shift" in event.modifiers:
            y = np.rint(np.asarray(event.position)[-2:] / self.um).astype(int)
            if np.all((y >= 0) & (y < self.shape)):
                i = int(self.s.labels[tuple(y)])
                if i:
                    self.select(i)
        else:
            self.tag_point(event.position)

    def _draw_stroke(self, event):
        r, c = event.viewbox
        k = self.channel.currentIndex()
        if r * self.columns + c != k:
            self.v.status = (
                f"draw in the tile '{self.s.tiles[k]['name']}', or choose "
                "another channel"
            )
            return
        self.stroke = [np.array(event.position)[-2:]]
        yield
        while event.type == "mouse_move":
            q = np.array(event.position)[-2:]
            if self.drawing and np.linalg.norm(q - self.stroke[-1]) > 0.3:
                self.stroke.append(q)
                self._preview()
            yield
        if self.drawing:
            self._finish()
