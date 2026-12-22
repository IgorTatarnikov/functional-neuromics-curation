"""Read ROIs from a suite2p output folder."""

import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np


class Suite2pLabels(NamedTuple):
    labels: np.ndarray
    accepted: np.ndarray
    image: np.ndarray


def labels_from_suite2p(folder) -> Suite2pLabels:
    """(labels, accepted, image) of one suite2p plane.

    folder: the plane folder (e.g. suite2p/plane0) with stat.npy, iscell.npy
    and ops.npy. labels: integer image of every ROI, 0 = background; label =
    suite2p ROI number + 1. accepted: only the ROIs marked as cells, same
    numbers. image: the mean image.

    A pixel shared by several ROIs goes to the one with the largest weight
    there; in accepted, only accepted ROIs compete for it.

    The files are pickles, which can run code when read: only open folders
    you trust."""
    folder = Path(folder)
    names = ("stat.npy", "iscell.npy", "ops.npy")
    missing = [n for n in names if not (folder / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"{folder} has no {', '.join(missing)}: give the plane folder, "
            "e.g. suite2p/plane0"
        )
    stat, iscell, ops = (np.load(folder / n, allow_pickle=True) for n in names)
    ops = ops.item()
    is_cell = np.asarray(iscell).reshape(len(iscell), -1)[:, 0] > 0
    if len(stat) != len(is_cell):
        raise ValueError(
            f"stat.npy has {len(stat)} ROIs but iscell.npy {len(is_cell)}"
        )
    shape = int(ops["Ly"]), int(ops["Lx"])
    image = np.asarray(ops["meanImg"])
    if image.shape != shape:
        raise ValueError(f"meanImg is {image.shape}, expected {shape}")

    def draw(which):
        out = np.zeros(shape, np.int32)
        best = np.full(shape, -np.inf)
        for i in which:
            y, x = stat[i]["ypix"], stat[i]["xpix"]
            w = np.asarray(stat[i]["lam"], float)
            win = w > best[y, x]
            out[y[win], x[win]] = i + 1
            best[y[win], x[win]] = w[win]
        lost = sorted({int(i) + 1 for i in which} - set(np.unique(out)))
        if lost:
            warnings.warn(
                f"ROIs hidden entirely under others: labels {lost}",
                stacklevel=3,
            )
        return out

    return Suite2pLabels(
        draw(range(len(stat))), draw(np.flatnonzero(is_cell)), image
    )
