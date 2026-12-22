import runpy
from pathlib import Path

import numpy as np

from fn_curation import Session


def test_synthetic_example(tmp_path):
    f = Path(__file__).parents[1] / "examples" / "synthetic.py"
    m = runpy.run_path(str(f))
    m["simulate"](tmp_path)
    s = Session.find(m["build"](tmp_path))
    ids = np.unique(s.labels)[1:]
    assert len(ids) == 60
    cand = s.arrays["cand"][s.arrays["cand_positive"]]
    near = []
    for i in ids:
        c = np.argwhere(s.labels == i).mean(0)
        near.append(np.hypot(*(cand[:, 1:] - c).T).min() * s.px_um < 3)
    present = np.arange(60) % 8 > 0
    assert np.mean(np.array(near)[present]) > 0.9
