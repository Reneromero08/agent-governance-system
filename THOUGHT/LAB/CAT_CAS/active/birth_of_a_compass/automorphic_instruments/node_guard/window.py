"""Post hoc perturbation study for all 24 packets. No grading labels enter.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B window.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from guardbase import P, check, finish, options, pins, require
from profiles import SOURCE, infer, measure
from instruments import ReflectionModel, Dirichlet

CASES = ((192, 8), (192, 16), (208, 8), (224, 8), (224, 16), (256, 8))


@lru_cache(maxsize=None)
def grid(width, density):
    line = 2.5+1j*np.arange(-width*density, width*density+1)/density
    return line, np.exp(-(line[:, None]-.5)*(.02*np.arange(-4, 5)))


def fit_local(prefix, r0, width, density):
    line, kernel = grid(width, density)
    spectrum = Dirichlet(P, prefix).evaluate(line)
    spectrum[[0, -1]] *= .5
    model = ReflectionModel(kernel, line, spectrum)
    result = minimize_scalar(lambda shift: model.defect(r0+shift),
                             bounds=(-.01, .01), method="bounded", options={"xatol": 1e-12})
    require(result.success, "Local fit failed")
    r = float(r0+result.x)
    return dict(r=r, defect=float(result.fun),
                raw=infer(float(prefix[0]), r, measure(prefix, r))["raw"])


def vary(p, fitted):
    prefix = np.asarray(p, float)
    rows = {f"{m}_{d}": fit_local(prefix, fitted["r"], m, d) for m, d in CASES}
    # A diagnostic change threshold, fixed before comparing the variants.
    rows["change_47"] = abs(rows["224_8"]["raw"][2]-fitted["raw"][2])
    rows["warn"] = rows["change_47"] > .01
    return rows


def run(write):
    frozen = pins("window.py", *SOURCE, "fits.json", "prefixes.json")
    jobs = list(zip(check("prefixes.json")["packets"], check("fits.json")["rows"], strict=True))
    with patch("builtins.open", side_effect=ValueError("Unexpected file read")), \
            patch("io.open", side_effect=ValueError("Unexpected file read")):
        rows = [vary(*job) for job in (jobs if write else reversed(jobs))]
    finish("windows.json", frozen, write, rows=rows if write else rows[::-1])


if __name__ == "__main__":
    run(options(__doc__).write)
