"""Infer the late Hecke weights jointly from the same rounded prefix at two reflection budgets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reflect212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band212 import check, committed, finish, options, pins, require
from choose188 import blind_map, loan
import design
from four208 import SCHEDULE, SITES
from pairbox206 import FLOORS

LAST = 152
P = tuple(n for n in range(2, LAST+1) if all(n%p for p in range(2,n)))
TAIL = P.index(109)
BUDGETS = (52,61)
EXTRA = (*SCHEDULE, *range(59,76,2))
SOURCES = ("reflect212.py", "REFLECTION212.md", "four208.py", "forecast206.py", "pairbox206.py",
           "predict208.py", "choose188.py", "../hidden_41/design.py", "eleven.json", "extension.json",
           "fifth.json")


def hecke(w):
    """Return a_1 to a_152 and their derivatives in the prime weights."""
    a = np.zeros(LAST+1)
    g = np.zeros((LAST+1,len(P)))
    a[1] = 1.
    for n in range(2,LAST+1):
        j = next(i for i,p in enumerate(P) if n%p == 0)
        p = P[j]
        m = n//p
        b = m//p if m%p == 0 else 0
        a[n] = w[j]*a[m]-a[b]
        g[n] = w[j]*g[m]-g[b]
        g[n,j] += a[m]
    return a[1:], g[1:]


def sites(r):
    return np.r_[np.log(2*np.pi*41/r)+np.array(design.STEPS)/100, np.arange(12)/100,
                 np.log(2*np.pi*47/r)+.06, np.log(2*np.pi*53/r)+np.array(SITES+EXTRA)/100]


def estimate(start, h, dk, size):
    n = len(start)
    # Unknowns are absolute prime weights and delta r. A fixed linearization
    # of the kernel suffices only while the changes to r remain small.
    require(n == len(P)+1 and start[-1] == 0. and not start[TAIL:].any(), "Prior")
    prior = np.r_[np.full(11, np.sqrt(3)*2e6), np.zeros(TAIL-11),
                  np.ones(len(P)-TAIL), 0.]
    x = start.copy()
    trace = []
    ids = np.r_[0:size, 61:61+size]
    for _ in range(3):
        a, g = hecke(x[:-1])
        z = h[ids]+x[-1]*dk[ids]
        b = design.both(z)
        floor = 1e-11*float(FLOORS["primary"])*(1+design.both(np.abs(z*a).sum(axis=1)))
        y = b@a
        m = np.column_stack((b@g, design.both(dk[ids])@a))
        jac = np.vstack((m/floor[:,None], np.diag(prior)))
        rhs = np.r_[-y/floor, (start-x)*prior]
        scale = np.linalg.norm(jac,axis=0)
        v, _, rank, sv = np.linalg.lstsq(jac/scale, rhs, rcond=None)
        require(rank == n and np.isfinite(v).all(), "Lost rank")
        step = v/scale
        x += step
        trace.append(dict(dr=float(x[-1]), condition=float(sv[0]/sv[-1]), step=float(max(abs(step))),
                          residual=float(max(abs(jac@step-rhs)))))
    require(abs(x[-1]) < 1e-6, "Nonlocal spectral step")
    return dict(pairs=size, trace=trace, weights=x[:-1].tolist(),
                cell_fraction=float(max(abs(x[:11]-start[:11]))*2e6))


def predict(job):
    packet, ext = job
    x, receipt = loan([v/1e6 for v in packet])
    fit = ext["fits"]["11"]
    require(fit["pairs"] == 46 and P[10] == 31 and P[TAIL-1] == 107, "Anchor")
    v = fit["values"]
    r = v["r"]
    start = np.r_[x, [v[str(p)] if p<=89 else 0. for p in P[11:]], 0.]
    u = sites(r)
    require(len(u) == 61 and len(SCHEDULE) == 17 and SCHEDULE[-1] == 57, "Site count")
    h, dk = design.kernel(u, r)
    require(h.shape == (122,LAST), "Kernel dimensions")
    answers = {str(c): estimate(start,h,dk,c) for c in BUDGETS}
    return dict(answers=answers, r=r, receipt=receipt)


def run(args):
    require(1 <= args.workers, "No workers")
    args.workers = min(args.workers, 2)
    committed("eleven", "extension", "fifth")
    src = pins(*SOURCES)
    jobs = list(zip(check("eleven.json")["packets"],check("extension.json")["rows"],strict=True))
    require(all(z for x,z in jobs), "Missing anchor")
    with patch.object(design,"LAST",LAST):
        rows = blind_map(predict, jobs, args)
    for c in BUDGETS:
        group = [q["answers"][str(c)] for q in rows]
        print(c, len(group), "max cell", max(t["cell_fraction"] for t in group),
              "max step in r", max(abs(s["dr"]) for t in group for s in t["trace"]),
              "107 range", min(t["weights"][TAIL-1] for t in group), max(t["weights"][TAIL-1] for t in group))
    finish("reflection.json",src,args.write,primes=P,budgets=BUDGETS,extra=EXTRA,rows=rows,
           scope="Secondary prediction. All forms with the original eleven observations. No reference weights.")


if __name__ == "__main__":
    run(options(__doc__))
