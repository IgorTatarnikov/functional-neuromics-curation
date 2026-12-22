"""Drives the window with real mouse events; needs a display with OpenGL."""

import os
import sys

import numpy as np
import pytest

from .test_core import make_session

pytestmark = pytest.mark.skipif(
    sys.platform == "linux"
    and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    reason="no display",
)


@pytest.fixture
def curator(tmp_path):
    from qtpy.QtWidgets import QApplication

    from fn_curation.window import Curator

    s, truth, _ = make_session(tmp_path)
    c = Curator(s)
    c.v.window.resize(1300, 800)
    c.v.window._qt_window.show()
    c.truth = truth
    for _ in range(20):
        QApplication.processEvents()
    yield c
    c.v.close()


def drag(c, tile, radius=30):
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    n = c.v.window._qt_viewer.canvas.native
    r, k = divmod(tile, c.columns)
    rows = c.v.canvas.grid.shape[0]
    mid = [n.width() * (k + 0.5) / c.columns, n.height() * (r + 0.5) / rows]
    a = np.linspace(0, 6, 30)
    p = [
        QPoint(*q)
        for q in (mid + radius * np.c_[np.cos(a), np.sin(a)])
        .astype(int)
        .tolist()
    ]
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(n, left, pos=p[0])
    for q in p[1:]:
        QTest.qWait(15)  # vispy drops moves less than 10 ms apart
        QTest.mouseMove(n, q)
        QApplication.processEvents()
    QTest.mouseRelease(n, left, pos=p[-1])
    QApplication.processEvents()


def test_tagging_and_drawing(curator):
    from fn_curation.window import Curator

    c = curator
    assert c.ids == [7, 8, 9]
    c.keys["1"]()
    t = c.tags[7]
    assert t["status"] == "matched" and t["lateral_offset_um"] < 1.1
    want = c.s.to_source(
        [t["depth_um"], t["plane_row"], t["plane_col"]], "exvivo"
    )
    got = [t["ex_z"], t["ex_row"], t["ex_col"]]
    assert np.allclose(want, got, atol=0.06)
    c.keys["g"]()
    assert c.sel == 8
    c.tag_point(c.truth[1, 1:] * c.um)
    assert c.tags[8]["cell_id"] != "" and abs(c.tags[8]["depth_um"] - 4) <= 2
    c.keys["n"]()
    c.keys["x"]()

    c.keys["d"]()
    assert c.channel.currentIndex() == 2  # the marker tile
    drag(c, 1)
    assert not c.drawn and c.drawing  # wrong tile
    drag(c, 2)
    assert len(c.drawn) == 1 and not c.drawing
    d = c.drawn[0]
    area = np.pi * (30 / c.v.scene.camera.zoom) ** 2
    assert d["channel"] == "GFP" and abs(d["area_um2"] / area - 1) < 0.1
    c.keys["."]()
    c.keys["t"]()

    again = Curator(c.s)
    assert [again.tags[i]["status"] for i in c.ids] == [
        "matched",
        "matched",
        "no_cell",
    ]
    assert again.drawn == c.drawn and len(again.shapes[0].data) == 1
    again.v.close()
