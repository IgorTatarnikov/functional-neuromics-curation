# fn-curation

Decide by eye which ex-vivo cell each in-vivo two-photon ROI is.

You have ROIs from functional imaging (e.g. suite2p) and a confocal stack of
the same tissue, already registered to each other with
[functional-neuromics-registration](https://github.com/IgorTatarnikov/functional-neuromics-registration).
Registration gets you to within a few um; this tool is for the last step,
matching single cells. It shows the ex-vivo channels in in-vivo space with the
ROI outlines on top, and you click the matching cell.

![The curation window, simulated data](docs/window.png)

**Words used here**

- *run*: the output folder of a registration (`run_export.json` and `.npz`).
- *pose*: the transform a run found, in-vivo um to ex-vivo um.
- *functional plane*: the in-vivo plane that was imaged over time and that the
  ROIs come from.
- *session*: a folder with everything the window needs. It is made once from
  the run, the images and the ROIs. It works on its own; with the original
  image files next to it, you can also look at those.

## Install

You need [git](https://git-scm.com), [uv](https://docs.astral.sh/uv/) and a
computer with a display.

```bash
git clone https://github.com/IgorTatarnikov/functional-neuromics-curation.git
cd functional-neuromics-curation
```

There is no separate install step: the first `uv run` fetches Python (3.12 or
newer) and the other packages, which needs internet and takes a while. Run all
commands below from this folder. To update later, run `git pull`.

Try it on simulated data:

```bash
uv run python examples/synthetic.py
```

## Curate a session someone gave you

A session folder holds `session.json` and `data.npz`, which is all you need to
curate. To look at the original stacks too, you need their OME-TIFFs: keep the
folders placed as you got them, or say where the files are with
`--originals path/to/folder`. Some of the channels are enough.

```bash
uv run fn-curation path/to/session
```

The path can also be the folder that contains the session, if the session is
called `curation`.

## Make a session

```python
import fn_curation as fc

plane = fc.labels_from_suite2p("suite2p/plane0")

fc.session_from_run(
    "path/to/run",
    "path/to/session",  # a new folder
    # the ex-vivo stack the run was made on
    {"GCaMP": "gcamp.ome.tif", "DAPI": "dapi.ome.tif"},
    plane.labels,
    accepted=plane.accepted,  # curate only the ROIs suite2p calls cells
    image=plane.image,
    slice_index=14,  # the functional plane's slice in the in-vivo stack
    nuclei="DAPI",
    marker="GCaMP",
    # optional, only to look at: other channels and the in-vivo stack
    originals={"AF546": "af546.ome.tif"},
    invivo={"green": "invivo.ome.tif", "red": "invivo_red.ome.tif"},
    # optional: which tiles to make, after the in-vivo mean image
    tiles=[
        ("GCaMP", "GCaMP"),
        ("DAPI + GCaMP", ("DAPI", "GCaMP", "DAPI")),  # red, green, blue
        ("DAPI", "DAPI"),
        ("red in vivo", "red"),
    ],
    hidden=["red in vivo"],  # off when the window opens
)
```

- Images are OME-TIFFs, or (z, row, col) arrays read any other way; arrays
  cannot be reopened as originals later. For one channel of a multichannel
  file, use `fc.Original("all.ome.tif", channel=1)`.
- The original files are not copied: the session remembers where they are,
  relative to itself. Files with a pyramid open fastest.
- `labels_from_suite2p` numbers the ROIs from 1: label = suite2p ROI + 1. It
  reads pickle files, so only use it on folders you trust.
- Without suite2p, `labels` is any integer image, 0 = background.
- If the run was made with `register(timecourse=...)`, `plane="name"` replaces
  `image` and `slice_index`.
- `nuclei` and `marker` are optional. With them the tool proposes cells: nuclei
  with marker around them.
- `tiles` is a list of (title, channel) or (title, (red, green, blue)). A
  channel comes from the ex-vivo stack or from `invivo`. Without it, every
  ex-vivo channel is a tile.
- `hidden` lists the titles of tiles that start unticked in the window.
- If the run used a binned stack, pass the full one and `bin=`.

Look at the result before curating: see "Check the orientation" below.

## Curate

The tile "in vivo" is the mean image the ROIs come from. The others are
channels of the stacks, as a max projection over a few um around the functional
plane. All tiles move together. Tick or untick any of them in the "channels"
list at the top right, and the rest fill the space.

| Colour | Meaning |
|---|---|
| white outline | the selected ROI |
| yellow outline | no decision yet |
| green / red / orange outline | matched / no matching cell / cannot tell |
| cyan circle, numbered | proposed cells for the selected ROI |
| green / orange circle | tagged cell, sure / unsure |
| pink outline | ROI you drew |

For each ROI:

1. Press `G` to go to the next ROI without a decision.
2. Compare the pattern of neighbouring cells, not only the one under the mask.
   Nearby ROIs should be shifted by about the same amount.
3. If nothing is there, the cell may be just out of the plane: `T` makes the
   projection thicker, `,` and `.` move it. Thick projections also produce
   chance overlaps, so confirm in a thin one.
4. Click the cell, or press the number of a proposed one. A click always tags
   the **selected** ROI, however far away; shift+click selects another ROI.
5. If the session has a second label, such as a red one seen both in vivo and ex
   vivo, tick its tiles and compare: does the cell have it on both sides?
6. If unsure, press `V` to see the original stack at this ROI (next section).
7. If there is no match, press `X` (no matching cell) or `O` (cannot tell).

| Key | Action |
|---|---|
| click | tag this cell for the selected ROI |
| shift+click | select the ROI under the cursor |
| `1`-`5` | tag a proposed cell |
| `G`, `N`, `B` | next to do, next, previous ROI |
| `X`, `O` | no matching cell, cannot tell / out of view |
| `U`, `C` | toggle sure / unsure, clear the decision |
| `,` `.` | projection up / down |
| `T` | projection thickness |
| `V` | open / close the original stack |
| `H` | hide / show the masks |
| `D`, `Esc` | draw a new ROI freehand on the "Draw on" channel, cancel |

Every change is saved at once and reloaded next time. There is no save button.

### Look at the original data

`V` opens the original stack in a second window: every slice and channel at
full resolution. It is not resampled, so it can be rotated or mirrored compared
with the tiles. "Original:" in the panel chooses between the stacks. The window
follows the ROI you select, and is only for looking: tag in the main one. It
needs the original OME-TIFFs; without them the button is greyed out.

In each slice, the ROIs are outlined where they fall in it:

- white: the selected ROI; a green circle marks its tagged cell
- bright yellow: the slice is within 6 um of the functional plane
- faint yellow: further away, so the cells there are not those of the ROI
- not drawn: beyond the depth range of the session (24 um by default)

The plane is usually tilted in the ex-vivo stack, so a slice shows only a strip
of the ROIs, which moves across as you scroll.

### Draw an ROI

Choose a tile under "Draw on", press `D`, and draw around the cell in that tile
with the mouse button down. Drawn ROIs are listed below the button: click one to
go to it, or delete it. They are kept apart from the tags.

## Results

Both files are written to the session folder, or to `--out FOLDER`.

`tags.csv`, one row per decided ROI:

| Column | Meaning |
|---|---|
| `roi_label` | value in the label image |
| `status` | `matched`, `no_cell` or `cannot_tell` |
| `confidence` | `sure` or `unsure`, for matches |
| `cell_id` | number of the proposed cell; empty if you clicked elsewhere |
| `depth_um` | cell's depth from the functional plane, + = deeper |
| `plane_row`, `plane_col` | cell in the in-vivo plane image, pixels |
| `lateral_offset_um` | distance from the ROI centre |
| `ex_source` | which ex-vivo stack the next columns refer to |
| `ex_z`, `ex_row`, `ex_col` | cell in that stack, 0-based voxels |

`drawn_rois.json` has the outline of each drawn ROI, in plane pixels and in the
voxels of the stack it was drawn on.

## What the inputs must satisfy

Checked, with an error if not:

- The run was saved with `save_run`, with its grids and prior.
- The best pose passed verification. Otherwise choose one with `verdict=`, or
  pass a refined one as `affine=` (4x4, in-vivo um to ex-vivo um; z, y, x).
- Each channel is on the run's ex-vivo grid, allowing for `bin=`.
- The plane image has the in-vivo stack's pixels (square), and the labels have
  the plane image's pixels.
- The functional plane falls inside the ex-vivo data.
- A folder that holds tags is never rebuilt, so tags cannot mix with another
  pose.

Not detectable, so check them yourself:

- **Orientation**: pass `transpose=True` if the plane image has rows and
  columns swapped relative to the stack. Undo other flips and rotations first.
- **Slice**: `slice_index` counts slices as acquired. Use `tilt=` if the plane
  is not parallel to the stack.
- **Original files**: `originals` and `invivo` must be the same stacks, on the
  same grid, as the ones registered.
- **File**: another stack or crop of the same shape is accepted. Coordinates
  refer to the array you pass in, so add the origin of any crop.
- **Accuracy**: refine the pose first if it is off by more than a few um.

### Check the orientation

A wrong `transpose` gives no error on a square image. In the window:

1. In the in-vivo tile, the outlines must sit on cells. If not, the labels do
   not belong to that image.
2. In the ex-vivo tiles, the pattern of cells should follow the outlines over
   the whole field, at least better than chance. If it does not anywhere, try
   the other `transpose` in a new folder, then the slice and the pose.

## Several ex-vivo stacks, or a non-linear transform

`build_session` takes any function that maps (depth um, row, col) in the plane
to (z, row, col) voxels in a file, one per stack:

```python
first = fc.plane_to_exvivo(fc.load_pose("path/to/run"), slice_index=14)


def second(points):
    return my_transform(first(points))  # first stack -> second stack


fc.build_session(
    "path/to/session",
    plane.image,
    plane.labels,
    1.35,  # um per pixel of the plane image
    {"first": fc.Source(first), "second": fc.Source(second)},
    {
        "GCaMP": fc.Channel("first", "gcamp.ome.tif"),
        # a crop: its first voxel is (0, 500, 800) in the full file
        "HCR": fc.Channel(
            "second", fc.Original("hcr.ome.tif", origin=(0, 500, 800))
        ),
    },
    accepted=plane.accepted,
)
```

## Develop

```bash
uv run pytest        # add --show-windows to watch the window tests
uv run ruff check
uv run mypy fn_curation
```

The window tests run hidden. They cover clicks, keys, drawing and what is shown
where, but nothing is painted, so look at the window after changing how it is
drawn. On Linux they still need a display to connect to and are skipped without.
