"""Seal the two conflicting readings, their correction and the 25-factor product.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B predict208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from unittest.mock import patch

import numpy as np

from band208 import P, check, finish, options, pins, require
from choose188 import blind_map, loan
import design
from forecast206 import SITES
from gas196 import POINTS, pairs
from missing208 import recover, trust
import monitor202 as model
from predict73 import NAMES, SCHEDULE, uncertainty
from reader208 import LINKS, reader
import shape204 as shape

COLUMNS = (*NAMES, "83", "89")
OFFSETS = (*SCHEDULE[3], 37, 39, 41, 43, 45)
DESIGNS = ((3, 11), (6, 12), (8, 13), (10, 14), (11, 14))
SRC = ("predict208.py", "missing208.py", "predict73.py", "PREDICT73.md", "feed73.py",
       "dominance206.py", "Dominance.lean", *LINKS, "predictions.json")


def offsets(size):
    return SCHEDULE[2] if size == 3 else OFFSETS[:size]


def columns(r, extra):
    # Evaluate only the seven columns beyond the frozen 96-term fit.
    u = np.r_[np.log(2*np.pi*41/r)+np.array(design.STEPS)/100, np.arange(12)/100,
              np.log(2*np.pi*47/r)+.06, np.log(2*np.pi*53/r)+np.array(SITES+extra)/100]
    h = np.exp(np.r_[u, -u])
    n = np.arange(97, 104)
    z = (2*np.pi*np.outer(h, n)).reshape(-1, 1)
    env = np.exp(-z*design.DECAY)
    env[:, [0, -1]] *= .5
    raw = np.sum(env*np.cos(r*design.T-z*design.SHIFT), axis=1)
    return design.both(raw.reshape(len(h), len(n))*(h[:, None]**1.5*n/192))


def solve(job, sites, n):
    center, y, m, shared, floor = shape.system(job)
    extra = n-8
    require(shape.TAIL[6:] == (67, 71, 73, 79, 83, 89) and len(y) == 35+len(sites),
            "Changed sites or modes")
    x = np.column_stack((m, shared[:, 11:11+extra]))
    e = np.column_stack((shared[:, :11], shared[:, 11+extra:], np.diag(floor)))
    op, diag = model.inverse(x, e)
    values = np.r_[center, np.zeros(extra)]+op@y
    require(np.isfinite(values).all(), "Invalid predictions")
    response = op[8:]@e
    errors = {k: uncertainty(v, 6-extra, len(y)) for k, v in
              zip(COLUMNS[8:n], response, strict=True)}
    fit = dict(values=dict(zip(COLUMNS[:n], values.tolist(), strict=True)),
               pairs=len(y), errors=errors, **diag)
    if n == 14:
        last = response[-1]
        fit.update(row=np.r_[np.sqrt(3)*last[:11], last[11:]].tolist(),
                   tail=(op[-1]@columns(job[1], sites)).tolist())
    return fit


def extended(packet, est, fits, repair):
    require(P[-1] == 37 and len(P) == 12, "Prefix")
    primes = (*P, *shape.TAIL, 97)
    early = est["six"]["raw"]
    x, receipt = loan([v/1e6 for v in packet])
    weights = [*x, *early[:4], early[5], *est["first"]["A"]["fit"]["raw"][6:8],
               *(fits["6"]["values"][p] for p in ("67", "71", "73", "79")),
               fits["8"]["values"]["83"], float(Q(repair["u"])), float(Q(repair["v"]))]
    require(len(primes) == len(weights) == 25 and receipt["before"] == receipt["after"], "Budget")
    z = np.exp(-np.outer(POINTS, np.log(primes)))
    p = np.prod(1/(1-z*np.array(weights)+z*z), axis=1)
    return dict(ratios=pairs(p[1:]/p[0]), weights=weights, receipt=receipt)


def combine(packet, est, fits):
    if est is None:
        return None
    repair = recover(packet, fits["10"], fits["11"])
    a, b = (est["second"][k]["response"] for k in ("A", "B"))
    delta = [Q(q)-Q(v) for q, v in zip(a, b, strict=True)]
    prior = est["second"]["hidden71"]
    correction = None
    if delta[11]:
        gain = delta[12]/delta[11]
        effect = gain*Q(fits["3"]["values"]["73"])
        correction = dict(gain=str(gain), original=prior, signed=str(Q(prior)-effect),
                          reverse=str(Q(prior)+effect))
    return dict(fits=fits, trust=trust(est, fits["3"]), feedback=correction, repair=repair,
                product=extended(packet, est, fits, repair) if repair["valid"] else None)


def run(args):
    src = pins(*SRC)
    packets = reader()
    details = check("predictions.json")["details"]
    active, jobs = [], []
    for i, (p, q) in enumerate(zip(packets, details, strict=True)):
        if q["estimates"] is not None:
            x = loan([v/1e6 for v in p])[0]
            t = q["estimates"]["six"]["raw"]
            active.append(i)
            jobs.append((x, t[4], t[0]))
    fits = [{} for _ in packets]
    require(design.LAST == 96, "Changed truncation")
    for count, n in DESIGNS:
        sites = offsets(count)
        with patch.multiple(model, TARGETS=COLUMNS[:n], kernel=lambda u, r: shape.append(u, r, SITES+sites)):
            values = blind_map(lambda job: solve(job, sites, n), jobs, args)
        for i, result in zip(active, values, strict=True):
            fits[i][str(count)] = result
        print("Extra pairs", count, "fits", len(values), flush=True)
    rows = [combine(p, d["estimates"], f) for p, d, f in zip(packets, details, fits, strict=True)]
    print("Blind warnings", Counter(r["repair"]["reject_shared"] for r in rows if r))
    print("Trust", Counter(r["trust"]["sequential"] for r in rows if r))
    finish("extension.json", src, args.write, rows=rows, designs=DESIGNS,
           extra={str(c): offsets(c) for c, n in DESIGNS}, points=pairs(POINTS[1:]),
           scope="Blind forecast from eleven rounded weights. All fitted rows share the original "
           "expansion point. The error models and the 103-mode tail are approximate.")


if __name__ == "__main__":
    run(options(__doc__))
