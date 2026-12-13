"""Exploratory three-weight reconstruction from the same twelve inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B third.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from unittest.mock import patch
import numpy as np

from base41 import BANDS, check, finish, options, pins, require
from diagnosis import response47


def infer(a2, r, sites):
    data = np.asarray(sites)
    direction = response47(sites, r, a2)
    columns = np.column_stack((data[:, 1:3], direction))
    xyz, _, rank, singular = np.linalg.lstsq(columns, data[:, 4], rcond=None)
    require(rank == 3 and np.isfinite(xyz).all(), "Three responses required")
    return dict(raw=xyz.tolist(), condition=singular[0]/singular[2])


def run(write):
    frozen = pins("third.py", "diagnosis.py", "design.py", "prefixes.json", "fits.json")
    rows, inputs = [check(f)["panels"] for f in ("fits.json", "prefixes.json")]
    panels = {}
    with patch("builtins.open", side_effect=ValueError("Unexpected file read")), \
            patch("io.open", side_effect=ValueError("Unexpected file read")):
        for k in BANDS:
            panels[k] = [infer(float(p[0]), f["r"], f["sites"])
                         for p, f in zip(inputs[k], rows[k], strict=True)]
    finish("third.json", frozen, write, panels=panels)


if __name__ == "__main__":
    run(options(__doc__).write)
