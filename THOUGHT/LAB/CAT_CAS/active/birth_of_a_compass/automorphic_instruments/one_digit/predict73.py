"""Predict the next weights from the fixed packet and the first six-parameter fit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B predict73.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from unittest.mock import patch

import numpy as np

from band206 import check, finish, options, pins, require
from choose188 import blind_map, loan
from forecast206 import LINKS, SITES, TEN
import monitor202 as model
from pairbox206 import FLOORS
from search206 import reader
import shape204 as shape

SCHEDULE = ((33,), (28, 33), (25, 29, 33), (21, 24, 27, 30, 33, 34))
NAMES = (*TEN, "73", "79")
SRC = ("predict73.py", "PREDICT73.md", *LINKS, "predictions.json")


def uncertainty(z, count, sites):
    require(len(z) == 11+count+sites, "Wrong response length")
    r = list(map(Q, z[:11]*np.sqrt(3)))
    t = list(map(Q, z[11:11+count]*2))
    f = list(map(Q, z[11+count:]))
    a, b, c = (sum(map(abs, w)) for w in (r, t, f))
    return dict(rounding=str(a), tail=str(b), floor=str(c),
                radius={k: str(a+b+c*v) for k, v in FLOORS.items()})


def solve(data, n):
    center, y, m, shared, floor = data
    extra = n-8
    require(shape.TAIL[6:] == (67, 71, 73, 79, 83, 89) and n in (11, 12), "Tail order")
    design = np.column_stack((m, shared[:, 11:11+extra]))
    noise = np.column_stack((shared[:, :11], shared[:, 11+extra:], np.diag(floor)))
    op, diag = model.inverse(design, noise)
    values = np.r_[center, np.zeros(extra)]+op@y
    require(np.isfinite(values).all(), "Nonfinite forecast")
    rows = {p: uncertainty(z, 6-extra, len(y)) for p, z in
            zip(NAMES[8:n], op[8:]@noise, strict=True)}
    return dict(values=dict(zip(NAMES[:n], values.tolist(), strict=True)), pairs=len(y),
                errors=rows, **diag)


def choose(row):
    for offsets in SCHEDULE:
        record = row[str(len(offsets))+"-11"]["errors"]
        if all(Q(record[p]["radius"]["primary"]) <= Q(1, 1000) for p in ("71", "73")):
            return len(offsets)
    return None


def run(args):
    src = pins(*SRC)
    packets = reader()
    details = check("predictions.json")["details"]
    jobs = []
    for p, q in zip(packets, details, strict=True):
        x = loan([v/1e6 for v in p])[0]
        six = q["estimates"]["six"]["raw"]
        jobs.append((x, six[4], six[0]))
    rows = [{} for _ in jobs]
    for offsets in SCHEDULE:
        sites = SITES+offsets
        with patch.object(model, "kernel", lambda u, r: shape.append(u, r, sites)):
            data = blind_map(shape.system, jobs, args)
        for n in ((11, 12) if len(offsets) >= 3 else (11,)):
            with patch.object(model, "TARGETS", NAMES[:n]):
                fits = blind_map(lambda d: solve(d, n), data, args)
            for row, fit in zip(rows, fits, strict=True):
                require(fit["pairs"] == 35+len(offsets), "Design size")
                row[str(len(offsets))+"-"+str(n)] = fit
    decisions = [choose(row) for row in rows]
    print("Decisions", decisions)
    finish("extension.json", src, args.write, rows=rows, decisions=decisions, offsets=SCHEDULE,
           scope="Extra pairs use the same inputs. No state identity or withheld weight enters the fit.")


if __name__ == "__main__":
    run(options(__doc__))
