import numpy as np
import pytest

from fn_curation import labels_from_suite2p


def write(folder, rois, iscell, shape=(12, 20)):
    folder.mkdir(exist_ok=True)
    stat = np.empty(len(rois), object)
    for i, (rows, cols, lam) in enumerate(rois):
        y, x = np.meshgrid(np.arange(*rows), np.arange(*cols), indexing="ij")
        weight = np.full(y.size, lam, np.float32)
        stat[i] = dict(ypix=y.ravel(), xpix=x.ravel(), lam=weight)
    np.save(folder / "stat.npy", stat)
    np.save(folder / "iscell.npy", np.c_[iscell, np.full(len(iscell), 0.5)])
    ops = dict(Ly=shape[0], Lx=shape[1], meanImg=np.ones(shape))
    np.save(folder / "ops.npy", ops)
    return folder


def test_labels_overlap_and_accepted(tmp_path):
    rois = [((1, 5), (1, 5), 1), ((3, 8), (3, 8), 2), ((1, 4), (15, 19), 1)]
    f = write(tmp_path / "plane0", rois, [1, 0, 1])
    r = labels_from_suite2p(f)
    assert r.image.shape == r.labels.shape == (12, 20)
    assert np.unique(r.labels).tolist() == [0, 1, 2, 3]
    assert r.labels[1, 1] == 1 and r.labels[2, 17] == 3
    assert r.labels[4, 4] == 2  # larger weight wins
    assert np.unique(r.accepted).tolist() == [0, 1, 3]
    assert r.accepted[4, 4] == 1  # not lost to a rejected ROI
    assert np.issubdtype(r.labels.dtype, np.integer)


def test_bad_folders(tmp_path):
    with pytest.raises(FileNotFoundError, match="plane folder"):
        labels_from_suite2p(tmp_path)
    f = write(tmp_path / "a", [((0, 2), (0, 2), 1)], [1, 1])
    with pytest.raises(ValueError, match="2"):
        labels_from_suite2p(f)
    rois = [((2, 4), (2, 4), 1), ((0, 6), (0, 6), 5)]
    with pytest.warns(UserWarning, match=r"\[1\]"):
        labels_from_suite2p(write(tmp_path / "b", rois, [1, 1]))
