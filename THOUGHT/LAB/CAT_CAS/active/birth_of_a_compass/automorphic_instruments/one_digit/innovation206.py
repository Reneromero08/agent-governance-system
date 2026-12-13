"""Check how much independent information distinguishes cancellation from fitting 71.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B innovation206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from statistics import median
from unittest.mock import patch

import mpmath as mp
import numpy as np

from band206 import check, finish, options, pins, require
from forecast206 import LINKS, loan, model, old, shape, five, solve, TEN
from search206 import reader

SRC = ("innovation206.py", "Dominance.lean", "dominance.json", *LINKS, "predictions.json")


def profile(data, size):
    center, y, m, shared, floor = (v[:size] if j else v for j, v in enumerate(data))
    v = mp.matrix(shared[:, 12].tolist())
    x = mp.matrix(np.column_stack((m, shared[:, 11])).tolist())
    n = mp.matrix(np.column_stack((shared[:, :11], shared[:, 12:], np.diag(floor))).tolist())
    weight = (n*n.T)**-1
    q = x.T*weight
    k = (q*x)**-1*q
    z = mp.matrix(y.tolist())
    a, s = k*z, k*v
    g = v-x*s
    h = g.T*weight
    information = (h*v)[0]
    t = (h*z)[0]/information
    # Cross-check the joint fit with the column omitted from the covariance.
    xx = mp.matrix(np.column_stack((m, shared[:, 11:13])).tolist())
    w = (n*n.T-v*v.T)**-1
    beta = mp.lu_solve(xx.T*w*xx, xx.T*w*z)
    require(abs(beta[9]-t) < mp.mpf("1e-40") and abs(beta[8]-a[8]+s[8]*t) < mp.mpf("1e-40"),
            "Promoting the 71 column changed the profile optimum")
    return information, t, a, s


def inspect(packet, expected):
    x = loan([v/1e6 for v in packet])[0]
    t = expected["six"]["raw"]
    f = expected["second"]
    with patch.multiple(model, kernel=five, TARGETS=old.NINE):
        data = shape.system((x, t[4], t[0]))
        require(solve(data, 34, 1) == f["A"] and solve(data, 35, 1) == f["B"], "Lost nested pair")
    with patch.object(model, "TARGETS", TEN):
        require(solve(data, 35, 2) == expected["ten"], "Joint drift")
    i, t0, a, s = profile(data, 34)
    j, t1, b, h = profile(data, 35)
    require(0 < i < j and h[8] != s[8], "No independent information")
    inc = (b[8]-a[8])/(h[8]-s[8])
    w = i/j
    full = b[8]-h[8]*t1
    corrected = b[8]-h[8]*inc
    tests = dict(mix=abs(t1-(w*t0+(1-w)*inc)), blend=abs(full-corrected-h[8]*w*(inc-t0)),
                 vector=mp.norm((a-b)-(s-h)*inc, mp.inf))
    require(max(tests.values()) < mp.mpf("1e-40"), "Profile discrepancy")
    frozen = float(Q(f["corrected"]))
    baseline = expected["ten"]["raw"][8]
    return dict(old_information=float(i), new_information=float(j), share=float(w),
                old71=float(t0), new71=float(t1), incremental71=float(inc),
                gap67=float(abs(full-corrected)), gap71=float(abs(t1-inc)),
                observed_gap67=abs(baseline-frozen), original_error=float(abs(frozen-corrected)),
                fit_error=float(abs(baseline-full)), tests={k: float(v) for k, v in tests.items()})


def run(write):
    src = pins(*SRC)
    packets = reader()
    bank = check("predictions.json")["details"]
    jobs = list(enumerate(zip(packets, bank, strict=True)))
    with mp.workdps(70):
        rows = [dict(packet=i, **inspect(p, d["estimates"])) for i, (p, d) in
                (jobs if write else jobs[::-1])]
    if not write:
        rows.reverse()
    def span(values):
        return [min(values), median(values), max(values)]
    summary = {k: span([r[k] for r in rows]) for k in
               ("share", "gap67", "gap71", "observed_gap67", "original_error", "fit_error")}
    worst = max(v for r in rows for v in r["tests"].values())
    print(summary, worst)
    finish("innovation.json", src, write, rows=rows, summary=summary, largest_residual=worst,
           precision=70, library=mp.__version__, scope="After scoring, re-solve frozen floating-point "
           "matrices at higher precision. Algebraic dependence, no new point forecast.")


if __name__ == "__main__":
    run(options(__doc__).write)
