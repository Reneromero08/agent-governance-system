"""Exploratory rescan. One query per sampled same-sign local dip of absolute value.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B probe.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq

from base47 import ARMS, check, finish, options, pins, require
from fit47 import Locked, SOURCES
from nodes41 import decide

GRID = np.arange(1, 385, dtype=float)/32


def suggestions(t, v):
    """Parabolic vertex from three same-sign neighbors. No fitted zero is accepted."""
    proposed = set()
    for j in range(1, len(v)-1):
        a, b, c = v[j-1:j+2]
        if (np.sign(a) == np.sign(b) == np.sign(c) != 0 and abs(b) <= min(abs(a), abs(c))
                and abs(b) < max(abs(a), abs(c))):
            delta = .5*(a-c)/(a-2*b+c)
            if 0 < abs(delta) <= .50000001:
                proposed.add(float(t[j]+delta*(t[j+1]-t[j])))
    return sorted(proposed)


def locate(task, t, v, count):
    roots = []
    for j, (lo, hi) in enumerate(zip(t, t[1:])):
        if v[j] == 0 and j and np.sign(v[j-1]) < 0 < np.sign(v[j+1]):
            roots.append(float(lo))
        elif v[j] == 0 and j and np.sign(v[j-1]) > 0 > np.sign(v[j+1]):
            roots.append(float(lo))
        elif np.sign(v[j]*v[j+1]) < 0:
            roots.append(float(brentq(lambda x: task([x])[0], lo, hi, xtol=1e-12)))
        if len(roots) == count:
            break
    return [round(r, 9) for r in roots]


def probe(task, count):
    v = np.array(task(GRID))
    require(v.shape == GRID.shape and np.isfinite(v).all(), "Grid")
    extra = suggestions(GRID, v)
    values = task(np.asarray(extra)) if extra else []
    events = []
    for t, y in zip(extra, values, strict=True):
        k = int(np.searchsorted(GRID, t))
        if np.sign(y) != np.sign(v[k-1]) == np.sign(v[k]):
            events.append(dict(left=[float(GRID[k-1]), float(v[k-1])],
                               right=[float(GRID[k]), float(v[k])], inside=[t, float(y)]))
    extended = sorted([*zip(GRID, v), *zip(extra, values)])
    t, vals = zip(*extended)
    require(all(np.isfinite(vals)), "New values")
    return dict(original=locate(task, GRID, v, count), roots=locate(task, t, vals, count),
                extra=len(extra), events=events)


def observe(job, count):
    packet, fit = job
    values = {}
    for arm in ARMS:
        instrument = Locked([*packet, *np.clip(fit["raw"][arm], -2., 2.)], fit["r"], 538124)
        values[arm] = probe(instrument.values, count)
        require(values[arm]["original"][:3] == fit["triples"][arm], "Coarse triple changed")
    return values


def run(args):
    matching = args.stage == "match"
    source = "waves.json" if matching else "probe_matches.json"
    frozen = pins("probe.py", *SOURCES, source, "fits.json", "../hardening/strict_match.py")
    before = None if matching else check(source)["rows"]
    jobs = list(zip(check("prefixes.json")["packets"], check("fits.json")["rows"], strict=True))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with patch("builtins.open", side_effect=ValueError("Unexpected file read")), \
                patch("io.open", side_effect=ValueError("Unexpected file read")):
            rows = list(pool.map(partial(observe, count=3 if matching else 4),
                                 jobs if args.write else reversed(jobs)))
    if not args.write:
        rows.reverse()
    if matching:
        wave = [t["first_three"] for t in check(source)["forms"]]
        result = {a: decide(wave, [r[a]["roots"] for r in rows]) for a in ARMS}
        finish("probe_matches.json", frozen, args.write, rows=rows, matches=result)
    else:
        require(all(r[a]["roots"][:3] == t[a]["roots"] and r[a]["events"] == t[a]["events"]
                    for r, t in zip(rows, before, strict=True) for a in ARMS), "Probe drift")
        finish("probe_fourth.json", frozen, args.write, rows=rows)


if __name__ == "__main__":
    run(options(__doc__, ("match", "fourth")))
