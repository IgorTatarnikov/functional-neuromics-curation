"""The curator's decisions on disk: tags.csv and drawn_rois.json. Both are
replaced atomically after every change."""

import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

FIELDS = [
    "roi_label",
    "status",
    "confidence",
    "cell_id",
    "depth_um",
    "plane_row",
    "plane_col",
    "lateral_offset_um",
    "ex_source",
    "ex_z",
    "ex_row",
    "ex_col",
]
STATUSES = ("matched", "no_cell", "cannot_tell")


def _replace(path, write):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as fh:
        write(fh)
    os.replace(tmp, path)


class Tags(dict):
    """ROI label -> row (dict with FIELDS keys)."""

    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        if self.path.exists():
            with open(self.path, newline="") as fh:
                reader = csv.DictReader(fh)
                if reader.fieldnames != FIELDS:
                    raise ValueError(
                        f"{self.path} has other columns than expected: "
                        "move it away to start a new one"
                    )
                self.update({int(r["roi_label"]): r for r in reader})

    def save(self):
        def write(fh):
            w = csv.DictWriter(fh, FIELDS)
            w.writeheader()
            w.writerows(self[i] for i in sorted(self))

        _replace(self.path, write)

    def decide(self, roi, status, **values):
        if status not in STATUSES:
            raise ValueError(status)
        old = self.get(roi, {}).get("confidence") or "sure"
        self[roi] = {
            **dict.fromkeys(FIELDS, ""),
            "roi_label": roi,
            "status": status,
            "confidence": old if status == "matched" else "",
            **values,
        }
        self.save()

    def clear_roi(self, roi):
        self.pop(roi, None)
        self.save()

    def toggle_sure(self, roi):
        t = self.get(roi)
        if t and t["status"] == "matched":
            sure = t["confidence"] == "sure"
            t["confidence"] = "unsure" if sure else "sure"
            self.save()

    def matched(self):
        return {i: t for i, t in self.items() if t["status"] == "matched"}

    def sharing(self, roi):
        """Other ROIs tagged with the same cell."""
        m = self.matched()
        if roi not in m:
            return []

        def same(a, b):
            if a["cell_id"] != "" and b["cell_id"] != "":
                return str(a["cell_id"]) == str(b["cell_id"])
            keys = ("plane_row", "plane_col")
            d = [float(a[k]) - float(b[k]) for k in keys]
            dz = float(a["depth_um"]) - float(b["depth_um"])
            return np.hypot(*d) < 2 and abs(dz) < 5

        return [i for i, t in m.items() if i != roi and same(t, m[roi])]


class Drawn(list):
    """ROIs drawn by hand, in drawing order."""

    NOTE = (
        "outline_plane: (row, col) in the reference image. outline_raw: "
        "(z, row, col) in the raw file of source, at depth_um from the "
        "functional plane. Closed polygons; the first point is not repeated."
    )

    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        if self.path.exists():
            self.extend(json.loads(self.path.read_text())["rois"])

    def save(self):
        content = dict(note=self.NOTE, rois=list(self))
        _replace(self.path, lambda fh: json.dump(content, fh, indent=1))

    def add(self, **values):
        n = 1 + max((int(d["id"][1:]) for d in self), default=0)
        now = datetime.now().isoformat(timespec="seconds")
        self.append(dict(id=f"D{n}", created=now, **values))
        self.save()

    def remove_at(self, k):
        self.pop(k)
        self.save()


def polygon_area(p):
    y, x = np.asarray(p, float).T
    return 0.5 * abs(np.dot(y, np.roll(x, 1)) - np.dot(x, np.roll(y, 1)))
