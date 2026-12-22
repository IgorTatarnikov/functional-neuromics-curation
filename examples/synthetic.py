"""Try the tool without data: simulate a small dataset and open it.

    uv run python examples/synthetic.py [folder]

Writes a suite2p folder, a registration run and two ex-vivo channels, then
builds a session exactly as for real data. Some simulated cells lie above or
below the functional plane, and some ROIs have no ex-vivo cell.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import fn_curation as fc

IV_SHAPE, IV_VOXEL = (30, 160, 160), (2.0, 1.4, 1.4)
EX_SHAPE, EX_VOXEL = (50, 300, 300), (2.0, 1.0, 1.0)
PLANE = 14


def paint(volume, centre, voxel, f, reach=14.0):
    """Add f(distance in um) around centre (indices) to volume."""
    r = [int(np.ceil(reach / v)) for v in voxel]
    lo = [max(int(c) - k, 0) for c, k in zip(centre, r)]
    hi = [min(int(c) + k + 1, n) for c, k, n in zip(centre, r, volume.shape)]
    box = tuple(slice(max(a, 0), max(b, 0)) for a, b in zip(lo, hi))
    axes = [np.arange(s.start, s.stop) for s in box]
    g = np.meshgrid(*axes, indexing="ij")
    d2 = sum(((a - c) * v) ** 2 for a, c, v in zip(g, centre, voxel))
    volume[box] += f(np.sqrt(d2))


def simulate(folder):
    rng = np.random.default_rng(3)
    run, plane0 = folder / "run", folder / "suite2p" / "plane0"
    run.mkdir(parents=True, exist_ok=True)
    plane0.mkdir(parents=True, exist_ok=True)

    # the pose: in-vivo um -> ex-vivo um (a small rotation and a shift)
    a = np.deg2rad(8)
    pose = np.eye(4)
    pose[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    pose[:3, 3] = [20, 50, 20]
    prior = dict(iv_pia_side="first_slice")
    meta = dict(
        verdicts=[dict(status="pass")],
        timecourse=[],
        prior=prior,
        iv_grid=dict(shape=IV_SHAPE, voxel_um=IV_VOXEL),
        ex_grid=dict(shape=EX_SHAPE, voxel_um=EX_VOXEL),
    )
    (run / "run_export.json").write_text(json.dumps(meta))
    np.savez(run / "run_export.npz", verdict0_refined=pose)

    # cells: (depth um from the plane, row, col), at least 15 um apart
    cells = []
    while len(cells) < 60:
        c = np.array([rng.uniform(-9, 9), *rng.uniform(10, 150, 2)])
        far = [np.hypot(*(c - o)[1:]) * IV_VOXEL[1] > 15 for o in cells]
        if all(far):
            cells.append(c)
    points = np.array(cells)
    to_exvivo = fc.plane_to_exvivo(fc.load_pose(run), PLANE)
    gcamp, dapi = np.full((2, *EX_SHAPE), 100.0)
    mean = np.full((1, *IV_SHAPE[1:]), 100.0)
    stat = []
    for i, (p, q) in enumerate(zip(points, to_exvivo(points))):
        if i % 8:  # every eighth cell is missing ex vivo
            ring = lambda r: 900 * np.exp(-(((r - 5) / 1.5) ** 2))  # noqa: E731
            paint(gcamp, q, EX_VOXEL, ring)
            paint(
                dapi, q, EX_VOXEL, lambda r: 1500 * np.exp(-((r / 3.5) ** 2))
            )
        flat = (0, *p[1:])
        ring = lambda r: 80 * np.exp(-(((r - 5) / 2) ** 2))  # noqa: E731
        paint(mean, flat, IV_VOXEL, ring)
        rows, cols = np.indices(IV_SHAPE[1:])
        d = np.hypot(rows - p[1], cols - p[2]) * IV_VOXEL[1]
        y, x = np.nonzero(d < 7)
        stat.append(dict(ypix=y, xpix=x, lam=(8 - d[y, x])))
    for q in rng.uniform((2, 5, 5), np.array(EX_SHAPE) - (2, 5, 5), (500, 3)):
        paint(dapi, q, EX_VOXEL, lambda r: 1200 * np.exp(-((r / 3.5) ** 2)))

    np.save(plane0 / "stat.npy", np.array(stat, object))
    np.save(plane0 / "iscell.npy", np.ones((len(stat), 2)))
    noisy = mean[0] + rng.normal(0, 4, mean.shape[1:])
    ops = dict(Ly=IV_SHAPE[1], Lx=IV_SHAPE[2], meanImg=noisy)
    np.save(plane0 / "ops.npy", ops)
    for name, v in dict(gcamp=gcamp, dapi=dapi).items():
        v = rng.normal(v, 15).clip(0)
        np.save(folder / f"{name}.npy", v.astype(np.uint16))


def build(folder):
    plane = fc.labels_from_suite2p(folder / "suite2p" / "plane0")
    return fc.session_from_run(
        folder / "run",
        folder / "session",
        {
            "GCaMP": np.load(folder / "gcamp.npy"),
            "DAPI": np.load(folder / "dapi.npy"),
        },
        plane.labels,
        accepted=plane.accepted,
        image=plane.image,
        slice_index=PLANE,
        nuclei="DAPI",
        marker="GCaMP",
        tiles=[
            ("GCaMP", "GCaMP"),
            ("DAPI", "DAPI"),
            ("DAPI + GCaMP", ("DAPI", "GCaMP", "DAPI")),
        ],
        title="synthetic example",
    )


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
    if not (out / "session" / "session.json").exists():
        simulate(out)
        build(out)
    print(f"session: {out / 'session'}")

    from fn_curation.cli import main

    main([str(out / "session")])
