import json
import shutil

import numpy as np
import pytest
import tifffile

from fn_curation import (
    Channel,
    Original,
    Session,
    Source,
    build_session,
    load_pose,
    plane_to_exvivo,
    session_from_run,
)
from fn_curation.tiff import OmeTiff

from .test_core import EX_SHAPE, EX_VOX, IV_SHAPE, cells, write_run
from .test_window import drag
from .test_window import pytestmark as needs_display


def write_tiff(path, data, axes, voxel=EX_VOX, levels=2):
    path.parent.mkdir(exist_ok=True)
    units = {f"PhysicalSize{a}Unit": "µm" for a in "XYZ"}
    sizes = {f"PhysicalSize{a}": v for a, v in zip("ZYX", voxel)}
    kw = dict(compression="zlib", tile=(64, 64), photometric="minisblack")
    with tifffile.TiffWriter(path, ome=True) as t:
        meta = dict(axes=axes, **sizes, **units)
        t.write(data, subifds=levels - 1, metadata=meta, **kw)
        for k in range(1, levels):
            t.write(data[..., :: 2**k, :: 2**k], subfiletype=1, **kw)
    return path


@pytest.fixture
def folder(tmp_path):
    run = write_run(tmp_path / "run", "last_slice")
    truth = [[0, 30, 30], [4, 50, 45], [-6, 35, 55]]
    ex = cells(plane_to_exvivo(load_pose(run), 8), truth)
    d = tmp_path / "bundle" / "original"
    d.parent.mkdir()
    write_tiff(d / "dapi.ome.tif", ex[0], "ZYX")
    write_tiff(d / "all.ome.tif", np.stack(ex[::-1], 1), "ZCYX")
    stack = np.random.default_rng(0).integers(0, 99, IV_SHAPE, np.uint16)
    write_tiff(d / "iv.ome.tif", stack, "ZYX", (2.0, 1.5, 1.5), 1)
    labels = np.zeros(IV_SHAPE[1:], np.uint16)
    for i, (_, r, c) in enumerate(truth):
        labels[r - 4 : r + 5, c - 4 : c + 5] = i + 7
    kw = dict(
        image=np.random.default_rng(1).uniform(50, 100, labels.shape),
        slice_index=8,
        nuclei="dapi",
        marker="gfp",
        depth_um=np.arange(-10, 11, 2.0),
    )
    files = {
        "dapi": d / "dapi.ome.tif",
        "gfp": Original(d / "all.ome.tif", channel=0),
    }
    session_from_run(
        run,
        d.parent / "session",
        files,
        labels,
        originals={"other": Original(d / "all.ome.tif", channel=1)},
        invivo={"green": d / "iv.ome.tif"},
        **kw,
    )
    arrays = dict(dapi=ex[0], gfp=ex[1])
    session_from_run(run, tmp_path / "arrays", arrays, labels, **kw)
    return tmp_path, ex, truth


def test_reading(folder):
    tmp, ex, _ = folder
    d = tmp / "bundle" / "original"
    t = OmeTiff(d / "all.ome.tif", 1)
    assert t.shape == EX_SHAPE and np.allclose(t.voxel_um, EX_VOX)
    assert [a.shape for a in t.levels] == [EX_SHAPE, (60, 60, 60)]
    assert np.array_equal(t[3:5, 10:90], ex[0][3:5, 10:90])
    with pytest.raises(ValueError, match="2 channels"):
        OmeTiff(d / "all.ome.tif", 2)
    tifffile.imwrite(d / "plain.tif", ex[0])
    assert OmeTiff(d / "plain.tif").voxel_um is None


def test_files_give_the_same_session_as_arrays(folder):
    tmp, _, _ = folder
    a = Session.find(tmp / "arrays")
    b = Session.find(tmp / "bundle" / "session")
    assert not a.originals
    for k in a.arrays:
        assert np.array_equal(a.arrays[k], b.arrays[k]), k
    names = {k: [e["name"] for e in v] for k, v in b.originals.items()}
    assert names == {"exvivo": ["dapi", "gfp", "other"], "invivo": ["green"]}
    # one slice deeper = the previous slice, because this stack is flipped
    p = b.to_source([[0, 30, 40], [2, 30, 40]], "invivo")
    assert np.allclose(p, [[8, 30, 40], [7, 30, 40]])


def test_originals_are_found_after_moving(folder):
    tmp, _, _ = folder
    shutil.move(tmp / "bundle", tmp / "elsewhere")
    s = Session.find(tmp / "elsewhere" / "session")
    assert len(s.original_files("exvivo")) == 3
    shutil.move(tmp / "elsewhere" / "original", tmp / "o")
    assert not s.original_files("exvivo")
    (tmp / "o" / "dapi.ome.tif").unlink()  # some channels are enough
    assert len(s.original_files("exvivo", tmp / "o")) == 2


def test_crops_and_missing_voxel_size(folder, tmp_path):
    tmp, ex, _ = folder
    one = np.ones((20, 20), np.uint16)
    d = tmp / "bundle" / "original"
    crop = write_tiff(d / "crop.ome.tif", ex[0][10:, 20:, 30:], "ZYX")
    src = {"e": Source(lambda p: np.asarray(p) * [0.5, 1, 1] + [30, 40, 50])}
    go = dict(reference=one, labels=one, px_um=1.0, sources=src)
    o = Original(crop, origin=(10, 20, 30))
    a = build_session(tmp / "c1", channels={"a": Channel("e", o)}, **go)
    b = build_session(tmp / "c2", channels={"a": Channel("e", ex[0])}, **go)
    a, b = Session.find(a), Session.find(b)
    assert np.array_equal(a.image("a"), b.image("a"))
    assert json.loads(json.dumps(a.originals))["e"][0]["origin"] == [
        10,
        20,
        30,
    ]
    tifffile.imwrite(d / "plain.tif", ex[0])
    bad = {"a": Channel("e", d / "plain.tif")}
    with pytest.raises(ValueError, match="voxel_um"):
        build_session(tmp / "c3", channels=bad, **go)


def red_session(folder, **more):
    tmp, ex, _ = folder
    d = tmp / "bundle" / "original"
    labels = Session.find(tmp / "arrays").labels
    tiles = [("gfp", "gfp"), ("red in vivo", "iv red"), ("red", "red")]
    kw = dict(image=labels + 1.0, slice_index=8, depth_um=[-2.0, 0.0, 2.0])
    out = session_from_run(
        tmp / "run",
        tmp / "red",
        {"gfp": ex[1], "red": ex[0]},
        labels,
        invivo={"iv red": d / "iv.ome.tif"},
        **{"tiles": tiles, "hidden": ["red in vivo"], **kw, **more},
    )
    return Session.find(out), tifffile.imread(d / "iv.ome.tif")


def test_invivo_channels_can_be_tiles(folder):
    s, stack = red_session(folder)
    shown = [(t["name"], t["shown"]) for t in s.tiles]
    assert shown == [
        ("in vivo", True),
        ("gfp", True),
        ("red in vivo", False),
        ("red", True),
    ]
    # centre of each 3 x 3 block = the stack's own pixel, on the plane
    assert np.array_equal(s.image("iv red")[1, 1::3, 1::3], stack[8])
    assert np.array_equal(s.image("iv red")[2, 1::3, 1::3], stack[7])
    with pytest.raises(ValueError, match="no tile"):
        red_session(folder, hidden=["nope"], overwrite=True)


@needs_display
def test_any_tile_can_be_hidden(folder):
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    from fn_curation.window import Curator

    s, _ = red_session(folder)
    c = Curator(s)
    c.v.window.resize(1300, 800)
    c.v.window._qt_window.show()

    def state():
        """tiles seen on screen, in grid order"""
        c_ = [k for k in range(4) if all(x.visible for x in c._layers(k))]
        none = [k for k in range(4) if any(x.visible for x in c._layers(k))]
        assert c_ == none == c.shown_tiles()
        order = [x for k in c_ for x in c._layers(k)]
        assert list(c.v.layers)[: len(order)] == order
        ticks = [c.ticks.item(k).checkState() for k in range(4)]
        checked = Qt.CheckState.Checked
        assert [k for k in range(4) if ticks[k] == checked] == c_
        return c_, c.v.canvas.grid.shape

    def tick(k, on):
        states = Qt.CheckState.Unchecked, Qt.CheckState.Checked
        c.ticks.item(k).setCheckState(states[on])

    assert state() == ([0, 1, 3], (1, 3))
    tick(2, True)
    assert state() == ([0, 1, 2, 3], (2, 2))
    tick(0, False)
    tick(1, False)
    assert state() == ([2, 3], (1, 2))
    w = c.window()
    want = s.image("red")[w[0] : w[-1] + 1].max(0)
    assert np.array_equal(c.im[3].data, want)
    # drawing follows the tiles' new places
    c.v.layers.selection.active = c.im[3]
    assert c.channel.currentIndex() == 3
    c.keys["d"]()
    for _ in range(20):
        QApplication.processEvents()
    seen, stroke = [], c._draw_stroke

    def spy(event):
        seen.append(tuple(event.viewbox))
        yield from stroke(event)

    c._draw_stroke = spy
    drag(c, 0)
    assert not c.drawn and c.drawing
    drag(c, 1)
    assert c.drawn[0]["channel"] == "red"
    assert seen == [(0, 0), (0, 1)]
    tick(2, False)
    tick(3, False)  # the last one stays
    assert state() == ([3], (1, 1))
    # a hidden tile chosen for drawing is shown; its image is up to date
    c.keys["."]()
    c.channel.setCurrentIndex(1)
    assert state() == ([1, 3], (1, 2))
    w = c.window()
    want = s.image("gfp")[w[0] : w[-1] + 1].max(0)
    assert np.array_equal(c.im[1].data, want)
    c.keys["h"]()
    tick(0, True)
    assert [m.visible for m in c.masks] == [False] * 4
    c.keys["h"]()
    assert state() == ([0, 1, 3], (1, 3))
    c.v.close()


@needs_display
def test_window_follows_the_selected_roi(folder):
    from fn_curation.window import Curator

    tmp, ex, truth = folder
    c = Curator(Session.find(tmp / "bundle" / "session"))
    c.keys["v"]()
    o = c.original
    assert [x.name for x in o.v.layers[:3]] == ["gfp", "dapi", "other"]
    truth = np.array(truth, float)
    for i, t in zip((7, 8, 9), truth):
        c.select(i)
        want = c.s.to_source([0, *t[1:]], "exvivo")[0] * EX_VOX
        assert abs(o.v.dims.point[0] - want[0]) <= EX_VOX[0]
        assert np.allclose(o.v.scene.camera.center[1:], want[1:], atol=0.8)
        # the outline surrounds the cell in the slice where the cell is
        z = c.s.to_source(t, "exvivo")[0] * EX_VOX
        p, depth = o.outlines_at(z[0])
        mine = o.ids == i
        assert np.allclose(p[mine].mean(0), z[1:], atol=0.8)
        assert np.allclose(depth[mine], t[0], atol=0.01)
        # every ROI is drawn, not only those around the selected one
        assert o.shown == {7, 8, 9}
        # closed outlines: each segment ends where another begins
        v = o.rois.data
        ends = {tuple(q) for q in np.round(v.sum(1), 3)}
        assert ends == {tuple(q) for q in np.round(v[:, 0], 3)}
        white = (np.asarray(o.rois.edge_color) == 1).all(1)
        assert white.sum() == mine.sum()
    c.select(8)
    c.tag_candidate(int(c.near[0]))
    at = o.cell.data[0]
    v = o.v.layers["dapi"].data[0]
    k = np.rint(np.divide(at, EX_VOX)).astype(int)
    assert np.asarray(v[tuple(k)]) > 1000  # the marker is on a nucleus
    # leaving the session's depth and coming back
    z = o.v.dims.point[0]
    o.v.dims.set_point(0, 0)
    assert not o.shown and not o.rois.visible
    o.v.dims.set_point(0, z)
    assert o.shown == {7, 8, 9} and o.rois.visible
    c.stack.setCurrentIndex(c.stack.findData("invivo"))
    assert c.original is not o and c.original.source == "invivo"
    c.keys["v"]()
    assert c.original is None
    c.v.close()
