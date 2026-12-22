import json

import numpy as np
import pytest

from fn_curation import (
    Channel,
    Session,
    Source,
    build_session,
    load_pose,
    plane_to_exvivo,
    session_from_run,
)
from fn_curation.store import Drawn, Tags, polygon_area

IV_SHAPE, IV_VOX = (20, 80, 80), (2.0, 1.5, 1.5)
EX_SHAPE, EX_VOX = (60, 120, 120), (2.0, 1.5, 1.5)
# mirrored in x, reversed in depth, shifted
POSE = np.array(
    [[-1, 0, 0, 70.0], [0, 1, 0, 20.0], [0, 0, -1, 150.0], [0, 0, 0, 1]]
)


def write_run(d, pia="first_slice", status="pass", planes=()):
    d.mkdir(exist_ok=True)
    meta = dict(
        verdicts=[dict(status=status)],
        timecourse=[dict(name=n, slice_index=k) for n, k, _ in planes],
        prior=dict(iv_pia_side=pia),
        iv_grid=dict(shape=IV_SHAPE, voxel_um=IV_VOX),
        ex_grid=dict(shape=EX_SHAPE, voxel_um=EX_VOX),
    )
    (d / "run_export.json").write_text(json.dumps(meta))
    images = {f"tc{i}_image": p[2] for i, p in enumerate(planes)}
    np.savez(d / "run_export.npz", verdict0_refined=POSE, **images)
    return d


@pytest.mark.parametrize("pia, z", [("first_slice", 3), ("last_slice", 16)])
def test_slice_order_follows_the_pia_side(tmp_path, pia, z):
    f = plane_to_exvivo(load_pose(write_run(tmp_path / "r", pia)), 3)
    um = np.array([z * 2.0 + 4.0, 10 * 1.5, 30 * 1.5])
    want = (POSE[:3, :3] @ um + POSE[:3, 3]) / EX_VOX
    assert np.allclose(f([[4.0, 10, 30]]), want)


def test_transpose_tilt_and_bin(tmp_path):
    pose = load_pose(write_run(tmp_path / "r"))
    plain = plane_to_exvivo(pose, 5)
    swapped = plane_to_exvivo(pose, 5, transpose=True)
    assert np.allclose(plain([[0, 10, 30]]), swapped([[0, 30, 10]]))
    tilted = plane_to_exvivo(pose, 5, tilt=(0.1, 0))
    assert np.allclose(tilted([[0, 10, 30]]), plain([[2.0, 10, 30]]))
    q, b = plain([[0, 10, 30]])[0], plane_to_exvivo(pose, 5, bin=4)
    # centre of binned pixel i = mean of raw pixels 4i .. 4i + 3
    assert np.allclose(b([[0, 10, 30]])[0], [q[0], *(q[1:] * 4 + 1.5)])


def test_pose_must_pass_or_be_chosen(tmp_path):
    r = write_run(tmp_path / "r", status="fail")
    with pytest.raises(ValueError, match="did not pass"):
        load_pose(r)
    assert load_pose(r, verdict=0).status == "fail"
    assert np.allclose(load_pose(r, affine=np.eye(4)).affine, np.eye(4))
    with pytest.raises(FileNotFoundError):
        load_pose(tmp_path)


def cells(to_raw, plane_points):
    """ex-vivo nuclei + marker rings at given plane coordinates"""
    g = np.stack(np.mgrid[tuple(map(slice, EX_SHAPE))], -1) * EX_VOX
    nuclei = np.full(EX_SHAPE, 100.0)
    marker = np.full(EX_SHAPE, 100.0)
    for c in to_raw(np.asarray(plane_points, float)) * EX_VOX:
        r = np.linalg.norm(g - c, axis=-1)
        nuclei += 2000 * np.exp(-((r / 3.5) ** 2))
        marker += 1500 * np.exp(-(((r - 5) / 1.5) ** 2))
    noise = np.random.default_rng(0).normal(0, 3, (2, *EX_SHAPE))
    return [(a + n).astype(np.uint16) for a, n in zip((nuclei, marker), noise)]


def make_session(tmp_path, pia="last_slice"):
    image = np.random.default_rng(1).uniform(50, 100, IV_SHAPE[1:])
    run = write_run(tmp_path / "run", pia, planes=[("p", 8, image)])
    truth = [[0, 30, 30], [4, 50, 45], [-6, 35, 55]]
    nuclei, marker = cells(plane_to_exvivo(load_pose(run), 8), truth)
    labels = np.zeros(IV_SHAPE[1:], np.uint16)
    for i, (_, r, c) in enumerate(truth):
        labels[r - 4 : r + 5, c - 4 : c + 5] = i + 7
    out = session_from_run(
        run,
        tmp_path / "s",
        {"dapi": nuclei, "gfp": marker},
        labels,
        plane="p",
        nuclei="dapi",
        marker="gfp",
        depth_um=np.arange(-10, 11, 2.0),
        tiles=[
            ("overlay", ("dapi", "gfp", "dapi")),
            ("GFP", "gfp"),
            ("DAPI", "dapi"),
        ],
    )
    return Session.find(out), np.array(truth, float), run


@pytest.mark.parametrize("pia", ["first_slice", "last_slice"])
def test_session_puts_cells_where_they_are(tmp_path, pia):
    s, truth, run = make_session(tmp_path, pia)
    cand = s.arrays["cand"][s.arrays["cand_positive"]]
    for t in truth:
        d = np.abs(cand - t)
        ok = (d[:, 0] <= 2) & (d[:, 1:].max(1) < 0.7)
        assert ok.sum() == 1, (t, cand)
    f = plane_to_exvivo(load_pose(run), 8)
    assert np.allclose(s.to_source(truth, "exvivo"), f(truth), atol=1e-6)


def test_inputs_on_other_grids_are_refused(tmp_path):
    run = write_run(tmp_path / "r")
    ex = np.zeros(EX_SHAPE, np.uint16)
    good = np.ones(IV_SHAPE[1:], np.uint16)
    kw = dict(slice_index=3)

    def go(channels, labels, image, **more):
        session_from_run(
            run, tmp_path / "x", channels, labels, image=image, **kw, **more
        )

    with pytest.raises(ValueError, match="ex-vivo grid"):
        go({"a": ex[:, ::2]}, good, good)
    with pytest.raises(ValueError, match="in-vivo stack's pixels|in-vivo"):
        go({"a": ex}, good, good[:40])
    with pytest.raises(ValueError, match="same pixels"):
        go({"a": ex}, good[:40], good)
    with pytest.raises(ValueError, match="integers"):
        go({"a": ex}, good.astype(float), good)
    with pytest.raises(ValueError, match="empty"):
        go({"a": ex}, good * 0, good)
    go({"a": ex}, good, good)
    with pytest.raises(FileExistsError):
        go({"a": ex}, good, good)


def test_rebuilding_never_reuses_old_tags(tmp_path):
    one = np.ones((20, 20), np.uint16)
    (tmp_path / "tags.csv").write_text("")
    with pytest.raises(FileExistsError, match="another pose"):
        build_session(tmp_path, one, one, 1.0, {}, {}, overwrite=True)


def test_plane_outside_the_data_is_an_error(tmp_path):
    one = np.ones((20, 20), np.uint16)
    far = Source(lambda p: np.asarray(p) + 1000)
    with pytest.raises(ValueError, match="outside"):
        build_session(
            tmp_path, one, one, 1.0, {"e": far}, {"a": Channel("e", one[None])}
        )


def test_tags_and_drawn_rois_reload(tmp_path):
    t = Tags(tmp_path / "tags.csv")
    pos = dict(plane_row=1, plane_col=2, depth_um=0)
    t.decide(3, "matched", cell_id=5, **pos)
    t.decide(4, "matched", cell_id=5, **pos)
    t.decide(9, "no_cell")
    t.toggle_sure(4)
    again = Tags(t.path)
    assert again[4]["confidence"] == "unsure"
    assert again.sharing(3) == [4]
    again.clear_roi(9)
    assert sorted(Tags(t.path)) == [3, 4]
    (tmp_path / "old.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="other columns"):
        Tags(tmp_path / "old.csv")

    d = Drawn(tmp_path / "drawn.json")
    d.add(channel="a")
    d.add(channel="b")
    d.remove_at(0)
    d.add(channel="c")
    assert [x["id"] for x in Drawn(d.path)] == ["D2", "D3"]
    assert polygon_area([[0, 0], [0, 2], [3, 2], [3, 0]]) == 6
