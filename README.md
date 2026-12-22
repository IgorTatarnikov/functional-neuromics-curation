# fn-curation

Match in-vivo two-photon ROIs (e.g. suite2p) to ex-vivo cells by eye, after
registration with
[functional-neuromics-registration](https://github.com/IgorTatarnikov/functional-neuromics-registration).

The ex-vivo channels are resampled into in-vivo space, flattened onto the
functional plane. The ROI masks are never resampled. A short max projection
through depth helps to find cells just out of the plane.

## Use

```python
import fn_curation as fc

fc.session_from_run(
    "path/to/run",  # folder with run_export.json / .npz
    "path/to/session",  # new folder
    {"GCaMP": gcamp, "DAPI": dapi},  # the ex-vivo stack of the run
    labels,  # integer ROI image, 0 = background
    plane="plane0",  # a register(timecourse=...) plane,
    # or image=..., slice_index=...
    nuclei="DAPI",
    marker="GCaMP",  # optional: propose candidate cells
)
```

```bash
uv run fn-curation path/to/session
```

The keys are listed at the top of `fn_curation/window.py`. Decisions go to
`tags.csv` and hand-drawn ROIs to `drawn_rois.json` in the session folder,
with coordinates in the ex-vivo file. Both are reloaded next time.

Several ex-vivo stacks, or a non-linear transform: use `build_session` with
your own `Source(to_raw)` functions.

## What the inputs must satisfy

Checked, with an error if not:

- The run was saved with `save_run`, with its grids and prior.
- The best pose passed verification; otherwise choose one with `verdict=` or
  pass a refined one as `affine=` (in-vivo um to ex-vivo um, z, y, x).
- Each channel is on the run's ex-vivo grid, or is its unbinned version and
  `bin=` gives the binning.
- The plane image has the in-vivo stack's pixels (square), and the labels
  have the plane image's pixels.
- The functional plane falls inside the ex-vivo data.
- A folder holding tags is never rebuilt, so tags cannot mix with a new pose.

Not detectable, so check them yourself:

- `transpose=True` if the plane image has rows and columns swapped relative
  to the stack. A square image gives no error when this is wrong. Other
  flips and rotations must be undone first.
- `slice_index` counts slices as acquired, before any pia-side flip.
  `tilt=` if the plane is not parallel to the stack.
- Channels of the right shape but from another stack, or cropped elsewhere.
- Coordinates refer to the array passed in: add the origin of any crop.
- The pose is accurate to a few um. If not, refine it first.

## Develop

```bash
uv sync
uv run pytest        # the window test needs a display
```
