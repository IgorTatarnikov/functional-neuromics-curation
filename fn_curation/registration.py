"""Read the output of functional-neuromics-registration.

``register`` / ``save_run`` write ``run_export.json`` + ``run_export.npz``:
poses and grids, but no images. Its conventions, which this module relies on:

- a pose maps in-vivo um (z, y, x) to ex-vivo um, um = index * voxel_um
- in-vivo z = 0 at the pia: a ``last_slice`` stack is flipped, so slice k as
  acquired is slice nz - 1 - k of the pose
- ex-vivo um refer to the array the run was made on, which is often binned
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .prepare import REFERENCE, Channel, Source, build_session


@dataclass
class Pose:
    affine: np.ndarray
    iv_shape: tuple
    iv_voxel_um: tuple
    ex_shape: tuple
    ex_voxel_um: tuple
    flipped: bool
    status: str = ""


def _export(run_dir):
    f = Path(run_dir) / "run_export.json"
    if not f.exists():
        raise FileNotFoundError(
            f"{f} is missing: save the run with neuromics_registration."
            "save_run"
        )
    return json.loads(f.read_text())


def load_pose(run_dir, verdict=None, affine=None) -> Pose:
    """verdict: index of the pose to use (default: the best, if it passed).
    affine: use this 4x4 um pose instead, e.g. one refined after the run."""
    m = _export(run_dir)
    if m.get("iv_grid") is None or m.get("ex_grid") is None:
        raise ValueError("the run has no grids: its frame is unknown")
    if m.get("prior") is None:
        raise ValueError("the run has no prior: slice order is unknown")
    status = "given"
    if affine is None:
        v = m["verdicts"]
        if verdict is None:
            if not v or v[0]["status"] != "pass":
                raise ValueError(
                    "the best pose did not pass verification "
                    f"({[x['status'] for x in v]}): check it, then choose "
                    "it with verdict=<index> or pass affine="
                )
            verdict = 0
        with np.load(Path(run_dir) / "run_export.npz") as z:
            affine = z[f"verdict{verdict}_refined"]
        status = v[verdict]["status"]
    a = np.eye(4)
    a[:3] = np.asarray(affine, float)[:3]
    return Pose(
        a,
        tuple(m["iv_grid"]["shape"]),
        tuple(m["iv_grid"]["voxel_um"]),
        tuple(m["ex_grid"]["shape"]),
        tuple(m["ex_grid"]["voxel_um"]),
        m["prior"]["iv_pia_side"] == "last_slice",
        status,
    )


def plane_to_exvivo(pose, slice_index, *, tilt=(0, 0), transpose=False, bin=1):
    """A function from plane coordinates (depth um, row, col) to (z, row, col)
    in the ex-vivo file.

    slice_index: slice of the in-vivo stack as acquired, may be fractional.
    tilt: slices per stack row and per stack col; slice_index is then the
    slice at stack pixel (0, 0). transpose: the reference image has rows and
    cols swapped relative to the stack (some suite2p / NWB exports).
    bin: lateral mean-binning of the file for the run (read_nd2(bin_xy=...));
    the result is in unbinned pixels."""

    def to_raw(points):
        p = np.asarray(points, float)
        row, col = (p[:, 2], p[:, 1]) if transpose else (p[:, 1], p[:, 2])
        s = slice_index + tilt[0] * row + tilt[1] * col
        if pose.flipped:
            s = pose.iv_shape[0] - 1 - s
        vz, vy, vx = pose.iv_voxel_um
        um = np.c_[s * vz + p[:, 0], row * vy, col * vx]
        i = (
            um @ pose.affine[:3, :3].T + pose.affine[:3, 3]
        ) / pose.ex_voxel_um
        i[:, 1:] = i[:, 1:] * bin + (bin - 1) / 2
        return i

    return to_raw


def session_from_run(
    run_dir,
    out,
    channels,
    labels,
    *,
    plane=None,
    image=None,
    slice_index=None,
    tilt=(0, 0),
    transpose=False,
    verdict=None,
    affine=None,
    bin=1,
    ex_file="",
    originals=None,
    invivo=None,
    **kwargs,
):
    """Session for one functional plane of a registration run.

    channels: {name: array (z, row, col) or OME-TIFF path}, the ex-vivo stack
    the run was made on, or its unbinned version with bin=. originals: the
    same for more channels of that stack, OME-TIFFs only, to look at.
    invivo: {name: OME-TIFF path}, the in-vivo stack as acquired, to look at.
    hidden={"in vivo": name} also puts one of them in the in-vivo tile.
    An Original instead of a path chooses a channel inside the file.
    plane: name of a time-course plane given to register(timecourse=...); or
    give image and slice_index.
    labels: ROI image on the same pixels as the plane image.
    Other keywords go to build_session (accepted, nuclei, marker, tiles...).
    """
    pose = load_pose(run_dir, verdict, affine)
    if plane is not None:
        tc = _export(run_dir)["timecourse"]
        names = [p["name"] for p in tc]
        if plane not in names:
            raise ValueError(f"no time-course plane {plane!r}: {names}")
        i = names.index(plane)
        slice_index = tc[i]["slice_index"]
        with np.load(Path(run_dir) / "run_export.npz") as z:
            image = z[f"tc{i}_image"]
    if image is None or slice_index is None:
        raise ValueError("give plane, or image and slice_index")
    _, ny, nx = pose.iv_shape
    want = (nx, ny) if transpose else (ny, nx)
    if np.shape(image) != want:
        raise ValueError(
            f"plane image {np.shape(image)} does not share the in-vivo "
            f"stack's pixels {want}: resample it onto the stack first"
        )
    _, vy, vx = pose.iv_voxel_um
    if not np.isclose(vy, vx, rtol=1e-3):
        raise ValueError(f"in-vivo pixels must be square, got {vy} x {vx} um")
    ex = {k: Channel("exvivo", a) for k, a in channels.items()}
    for name, c in ex.items():
        a = c.data
        if any(c.origin) or tuple(c.step) != (1, 1, 1):
            raise ValueError(
                f"channel {name!r}: crops need build_session, a run maps "
                "into the whole stack"
            )
        got = (a.shape[0], a.shape[1] // bin, a.shape[2] // bin)
        if got != tuple(pose.ex_shape):
            raise ValueError(
                f"channel {name!r} {tuple(a.shape)} with bin={bin} is not "
                f"the run's ex-vivo grid {pose.ex_shape}"
            )
    to_raw = plane_to_exvivo(
        pose, slice_index, tilt=tilt, transpose=transpose, bin=bin
    )
    sources = {"exvivo": Source(to_raw, str(ex_file), dict(originals or {}))}
    if invivo:

        def to_stack(points):
            p = np.asarray(points, float)
            row, col = (p[:, 2], p[:, 1]) if transpose else p[:, 1:].T
            down = -1 if pose.flipped else 1
            s = slice_index + tilt[0] * row + tilt[1] * col
            return np.c_[s + down * p[:, 0] / pose.iv_voxel_um[0], row, col]

        sources["invivo"] = Source(to_stack, "", dict(invivo))
        kwargs.setdefault("reference_source", "invivo")
        name = (kwargs.get("hidden") or {}).get(REFERENCE)
        if name in invivo:
            if name in ex:
                raise ValueError(
                    f"{name!r} names an in-vivo and an ex channel"
                )
            ex[name] = Channel("invivo", invivo[name])
    return build_session(
        out,
        image,
        labels,
        vy,
        sources,
        ex,
        **kwargs,
    )
