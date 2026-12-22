"""Build a session: ex-vivo channels flattened onto the functional plane."""

import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .candidates import find_candidates
from .session import VERSION
from .tiff import OmeTiff

MAP_FIRST, MAP_STEP = -4, 4
REFERENCE = "in vivo"


@dataclass
class Original:
    """An OME-TIFF to look at next to the flattened tiles. It is not copied:
    the session keeps its path. raw index = origin + step * index in the
    file. voxel_um: of the file (z, row, col); default, from its metadata."""

    path: str | Path
    channel: int = 0
    origin: tuple = (0, 0, 0)
    step: tuple = (1, 1, 1)
    voxel_um: tuple | None = None


@dataclass
class Source:
    """A raw stack. to_raw maps plane coordinates (depth um, row, col) to its
    (z, row, col) indices. file is recorded for provenance only.
    originals: {name: Original or path}, more of its channels to look at;
    channels that are given as files are added by themselves."""

    to_raw: Callable
    file: str = ""
    originals: dict = field(default_factory=dict)


@dataclass
class Channel:
    """One ex-vivo image: a (z, row, col) array, anything that supports
    slicing, or an OME-TIFF as a path or an Original. raw index = origin +
    step * index in data (for a crop or resampled copy)."""

    source: str
    data: Any
    origin: tuple = (0, 0, 0)
    step: tuple = (1, 1, 1)
    original: Original | None = field(default=None, init=False)

    def __post_init__(self):
        if isinstance(self.data, str | Path):
            self.data = Original(self.data, 0, self.origin, self.step)
        if isinstance(self.data, Original):
            self.original = o = self.data
            self.origin, self.step = o.origin, o.step
            self.data = OmeTiff(o.path, o.channel)


def _originals(out, name, source, channels):
    """What session.json says about the original files of one source."""
    files = {k: c.original for k, c in channels.items() if c.source == name}
    files = {k: o for k, o in files.items() if o is not None}
    seen = {(Path(o.path).resolve(), o.channel) for o in files.values()}
    for k, o in source.originals.items():
        o = o if isinstance(o, Original) else Original(o)
        if (Path(o.path).resolve(), o.channel) not in seen:
            files[k] = o
    listed = []
    for k, o in files.items():
        voxel = o.voxel_um or OmeTiff(o.path, o.channel).voxel_um
        if voxel is None:
            raise ValueError(f"{o.path} has no voxel size: give voxel_um")
        path = Path(o.path).resolve()
        try:  # relative, so that both folders can be moved together
            path = Path(os.path.relpath(path, out.resolve()))
        except ValueError:  # another drive on Windows
            pass
        listed.append(
            dict(
                name=k,
                path=path.as_posix(),
                channel=o.channel,
                origin=[float(v) for v in o.origin],
                step=[float(v) for v in o.step],
                voxel_um=[float(v) for v in voxel],
            )
        )
    return listed


def _nodes(depth, n):
    a = [np.arange(MAP_FIRST, k + 2 * MAP_STEP, MAP_STEP) for k in n]
    g = np.stack(np.meshgrid(depth, *a, indexing="ij"), -1)
    return g.astype(float)


def flatten(channel, raw_map, shape, upsample):
    """channel sampled on every depth plane, upsample x finer than the
    reference image. Linear; 0 outside the data."""
    q = (raw_map - np.reshape(channel.origin, (3, 1, 1, 1))) / np.reshape(
        channel.step, (3, 1, 1, 1)
    )
    size = np.array(channel.data.shape)
    lo = np.clip(np.floor(q.min((1, 2, 3))).astype(int) - 1, 0, size)
    hi = np.clip(np.ceil(q.max((1, 2, 3))).astype(int) + 2, 0, size)
    if np.any(hi <= lo):
        raise ValueError(
            f"the functional plane lies outside channel data {tuple(size)}: "
            "wrong pose, crop origin or binning?"
        )
    block = np.asarray(channel.data[tuple(map(slice, lo, hi))])
    q = q - lo.reshape(3, 1, 1, 1)
    ny, nx = (s * upsample for s in shape)
    # fine pixel i covers the reference image without shifting it
    fine = [(np.arange(k) - (upsample - 1) / 2) / upsample for k in (ny, nx)]
    at = np.stack(np.meshgrid(*fine, indexing="ij")).reshape(2, -1)
    at = (at - MAP_FIRST) / MAP_STEP
    whole = np.issubdtype(block.dtype, np.integer)

    def one(i):
        p = np.stack([ndi.map_coordinates(m[i], at, order=1) for m in q])
        v = ndi.map_coordinates(block, p, order=1, output=np.float32)
        return (np.rint(v) if whole else v).astype(block.dtype).reshape(ny, nx)

    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(one, range(q.shape[1]))))


def local_contrast(image):
    """Log image, normalised to its surroundings, for display."""
    v = np.log(np.maximum(image, max(np.percentile(image, 0.1), 1e-3)))
    v = v - ndi.gaussian_filter(v, 15)
    return (v / np.sqrt(ndi.gaussian_filter(v**2, 30) + 1e-9)).astype(
        np.float32
    )


def build_session(
    out,
    reference,
    labels,
    px_um,
    sources,
    channels,
    *,
    accepted=None,
    tiles=None,
    hidden=None,
    nuclei=None,
    marker=None,
    reference_source=None,
    depth_um=None,
    upsample=3,
    title="fn-curation",
    overwrite=False,
):
    """Write session.json + data.npz to out.

    reference: 2D mean image of the functional plane. labels: integer ROI
    image on the same pixels, 0 = background. accepted: the same with only
    the ROIs to curate (default: all). px_um: reference pixel size.
    sources: {name: Source}. channels: {name: Channel}.
    tiles: [(title, channel name)] or [(title, (red, green, blue))] in display
    order (default: every channel that is not hidden); the reference is
    always first and called "in vivo".
    hidden: {tile title: channel name}, a second channel in that tile, e.g. a
    red label. It is off until the curator turns it on.
    nuclei, marker: channel names used to propose candidate cells; without
    them cells are tagged by clicking only.
    reference_source: source holding the in-vivo stack, for the coordinates
    of ROIs drawn on the reference."""
    out = Path(out)
    if (out / "session.json").exists() and not overwrite:
        raise FileExistsError(f"{out} has a session; pass overwrite=True")
    for name in ("tags.csv", "drawn_rois.json"):
        if (out / name).exists():
            raise FileExistsError(
                f"{out / name} belongs to the session already there: its "
                "coordinates would be wrong under another pose. Build into "
                "a new folder, or move it away"
            )
    reference, labels = np.asarray(reference), np.asarray(labels)
    if reference.ndim != 2 or labels.shape != reference.shape:
        raise ValueError(
            f"reference {reference.shape} and labels {labels.shape} must be "
            "2D and share the same pixels"
        )
    for a in (labels, accepted):
        if a is not None and not np.issubdtype(a.dtype, np.integer):
            raise ValueError("labels must be integers, 0 = background")
    if accepted is not None and accepted.shape != labels.shape:
        raise ValueError("accepted must have the same shape as labels")
    if not (labels if accepted is None else accepted).any():
        raise ValueError("no ROIs to curate: the label image is empty")
    if (nuclei is None) != (marker is None):
        raise ValueError("give both nuclei and marker, or neither")
    hidden = dict(hidden or {})
    if tiles is None:
        tiles = [(k, k) for k in channels if k not in hidden.values()]
    titles = [REFERENCE, *(t[0] for t in tiles)]
    if unknown := set(hidden) - set(titles):
        raise ValueError(f"hidden: no tile {sorted(unknown)} in {titles}")
    if unknown := set(hidden.values()) - set(channels):
        raise ValueError(f"hidden: no channel {sorted(unknown)}")
    depth = np.arange(-24, 25, 2.0) if depth_um is None else depth_um
    depth = np.asarray(depth, float)
    if len(depth) < 2 or not np.allclose(np.diff(depth), depth[1] - depth[0]):
        raise ValueError("depth_um must be evenly spaced")
    if (
        nuclei is not None
        and channels[nuclei].source != channels[marker].source
    ):
        raise ValueError("nuclei and marker must come from the same source")

    originals = {
        k: files
        for k, s in sources.items()
        if (files := _originals(out, k, s, channels))
    }
    nodes = _nodes(depth, labels.shape)
    maps = {
        name: np.moveaxis(
            s.to_raw(nodes.reshape(-1, 3)).reshape(nodes.shape), -1, 0
        )
        for name, s in sources.items()
    }
    data = {f"map_{k}": v for k, v in maps.items()}
    for name, c in channels.items():
        data[f"image_{name}"] = flatten(
            c, maps[c.source], labels.shape, upsample
        )
    if nuclei is not None:
        at, score, positive = find_candidates(
            data[f"image_{nuclei}"],
            data[f"image_{marker}"],
            px_um / upsample,
            depth[1] - depth[0],
        )
        row_col = (at[:, 1:] - (upsample - 1) / 2) / upsample
        data["cand"] = np.c_[depth[at[:, 0]], row_col]
    else:
        data["cand"] = np.zeros((0, 3))
        score, positive = np.zeros(0), np.zeros(0, bool)

    def tile(name, image):
        rgb = isinstance(image, tuple | list)
        first = channels[next(k for k in image if k) if rgb else image]
        key = "rgb" if rgb else "image"
        return {"name": name, key: image, "source": first.source}

    show = [{"name": REFERENCE, "image": None, "source": reference_source}]
    show += [tile(a, b) for a, b in tiles]
    for t in show:
        t["hidden"] = hidden.get(t["name"])
    meta = dict(
        version=VERSION,
        title=title,
        px_um=float(px_um),
        upsample=int(upsample),
        tiles=show,
        sources={k: s.file for k, s in sources.items()},
        originals=originals,
        marker=marker,
        candidate_source=channels[marker or next(iter(channels))].source,
        map_first_px=MAP_FIRST,
        map_step_px=MAP_STEP,
    )
    if accepted is not None:
        data["accepted"] = accepted
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "data.npz",
        depth_um=depth,
        reference=local_contrast(reference),
        labels=labels,
        cand_score=score,
        cand_positive=positive,
        **data,
    )
    (out / "session.json").write_text(json.dumps(meta, indent=1))
    return out
