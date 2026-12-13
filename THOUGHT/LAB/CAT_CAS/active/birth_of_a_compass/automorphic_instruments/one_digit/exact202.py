"""Check the monitor projection independently by rational elimination on the numerical system.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B exact202.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256
import numpy as np

from band202 import check, finish, options, pins, require
from choose188 import loan
from forecast202 import LINKS
from monitor202 import OUT, inverse, system


def rationals(m):
    return np.vectorize(lambda t: Q(float(t)), otypes=[object])(m)


def solve(a, b):
    n = len(a)
    t = np.hstack((a, b))
    for j in range(n):
        i = next(i for i in range(j, n) if t[i, j])
        t[[i, j]] = t[[j, i]]
        t[j] = t[j]/t[j, j]
        for i in range(n):
            if i != j:
                t[i] -= t[i, j]*t[j]
    require(np.array_equal(t[:, :n], np.eye(n, dtype=int)), "Elimination drift")
    return t[:, n:]


def check_one(x, anchor, d):
    center, y, m, n = system(x, anchor["r"], anchor["inferred"])
    a, _ = inverse(m[:OUT], n[:OUT])
    require(center.tolist() == d["center"] and
            (center+a@y[:OUT]).tolist() == d["values"]["outer"], "Outer replay")
    # Treat the recorded outer operator as given. Never reuse floating null vectors.
    h = rationals(m[OUT:])
    z = np.hstack((-solve(h[:5].T, h[5:].T).T, rationals(np.eye(7))))
    require((z@h == 0).all(), "Monitor responds to a fitted direction")
    b = z@rationals(n[OUT:])
    u = rationals(a[3:4])@rationals(n[:OUT])
    l = solve(b@b.T, b@u.T).T
    v = l@b
    require(((u-v)@b.T == 0).all(), "Nonorthogonal residual")
    risk = lambda t: (t@t.T)[0, 0]
    before, after, size, reverse = map(risk, (u, u-v, v, u+v))
    require(after+size == before and reverse == before+3*size and size > 0, "Loss identity")
    correction = (l@(z@rationals(y[OUT:])))[0]
    stats = [before, after, size, reverse, correction]
    encoded = "|".join(map(str, stats)).encode()
    return dict(hash=sha256(encoded).hexdigest(), correction=float(correction),
                reduction=float(size/before), error=abs(float(correction)-d["shift"][3]),
                risk_relative=abs(float(after)/d["model"]["risks"]["monitor"][3]-1))


def run(write):
    src = pins("exact202.py", *LINKS, "eleven.json", "predictions.json")
    packets = check("eleven.json")["packets"]
    rows = []
    for i, (p, trial) in enumerate(zip(packets, check("predictions.json")["details"], strict=True)):
        x, receipt = loan([q/10**6 for q in p])
        final = trial["attempts"][-1]
        require(final["fit"]["receipt"] == receipt, "Wrong input")
        if not final["alarms"]:
            t = check_one(x, final["fit"]["wide"], trial["estimates"])
            rows.append(dict(packet=i, **t))
    maximum = {k: max(q[k] for q in rows) for k in ("error", "risk_relative")}
    print("Checked", len(rows), "rational projections", maximum)
    finish("exact.json", src, write, rows=rows, maximum=maximum,
           scope="Rebuilt binary64 linear model, fixed outer row 47. No nonlinear or analytic guarantee.")


if __name__ == "__main__":
    run(options(__doc__).write)
