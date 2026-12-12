"""Score only finite, complete, strictly ordered ordinal fingerprints.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
from math import isfinite

import numpy as np
from scipy.optimize import brentq


def signature_ok(values, count):
    return (len(values) == count and count > 0 and all(isfinite(x) and x > 0 for x in values)
            and all(a < b for a, b in zip(values,values[1:])))


def root_scan(task, spacing=.125, offset=0., start=.125, count=4, stop=36.):
    steps = np.arange(start+offset, stop, spacing)
    grid = np.unique(np.r_[steps, stop])
    values = np.asarray(task(grid))
    if not np.isfinite(values).all() or np.all(values == 0):
        return []
    roots = []
    for j, (a,b) in enumerate(zip(values,values[1:])):
        if a == 0 and j and np.sign(values[j-1])*np.sign(b) < 0:
            roots.append(float(grid[j]))
        elif np.sign(a)*np.sign(b) < 0:
            roots.append(float(brentq(lambda t: task([t])[0],grid[j],grid[j+1],xtol=1e-12)))
        if len(roots) == count:
            break
    return [round(r,9) for r in roots]


def comparison(a, b, count):
    if not signature_ok(a,count) or not signature_ok(b,count):
        return None
    # All numbers entering the score are rounded to 1e-9. Use integer
    # differences so exact ties at .03 behave consistently.
    return max(abs(round(x*10**9)-round(y*10**9)) for x,y in zip(a,b,strict=True))


def score(left, right, count):
    if len(left) != len(right):
        raise ValueError("Paired panels must contain the same number of rows")
    distances = [[comparison(a,b,count) for b in right] for a in left]
    status = [[d is not None and d <= 30_000_000 for d in row] for row in distances]
    good = sum(row[j] for j,row in enumerate(status))
    wrong = sum(v for j,row in enumerate(status) for k,v in enumerate(row) if j != k)
    nearest = 0
    for j,row in enumerate(distances):
        distances_with_data = [v for v in row if v is not None]
        if distances_with_data:
            best = min(distances_with_data)
            nearest += int(row[j] == best and row.count(best) == 1)
    return dict(true=good,false=wrong,nearest=nearest,
                abstentions=sum(row[j] is None for j,row in enumerate(distances)),
                distances=distances)


def series_task(grid, samples):
    weights = samples.copy()*(grid[1]-grid[0])
    weights[[0,-1]] *= .5
    return lambda t: np.sin(np.outer(t,grid))@weights
