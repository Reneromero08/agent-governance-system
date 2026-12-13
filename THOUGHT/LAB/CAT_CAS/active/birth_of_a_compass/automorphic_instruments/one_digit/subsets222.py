"""Test every subset of the four inferred primes in the last wave sum at one frozen fit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh subsets222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band222 import prior, route, options, require
import rebuild222 as base

PRIMES = (37, 41, 43, 47)
MASKS = tuple(range(1 << len(PRIMES)))


def active(mask):
    return [p for i,p in enumerate(PRIMES) if mask & (1 << i)]


def trial(job,contour,order):
    packet,b,s = job
    _,receipt = base.loan([v/1e6 for v in packet])
    require(receipt==b["fit"]["receipt"]==s["receipt"] and not s["abstained"],"Unpaired forecasts")
    weights = np.array(s["fit"]["weights"][:15])
    require(weights.shape==(15,) and np.isfinite(weights).all(),"Incomplete fit")
    fit = dict(receipt=receipt,wide=dict(r=s["r"]))
    cache = base.Cache(contour)
    out = {}
    for mask in order:
        x = weights.copy() if mask else weights[:11].copy()
        if mask:
            for i in range(len(PRIMES)):
                if not mask & (1 << i):
                    x[i+11] = 0.
        out[mask] = base.forecast198.forecast(x,fit,cache)
    return out


def summarize(arms,n):
    complete = [m for m in MASKS if arms[str(m)]["counts"]["joint"]==n]
    size = min((m.bit_count() for m in complete),default=None)
    needed = [p for p in PRIMES if complete and all(p in active(m) for m in complete)]
    return dict(complete=complete,minimum=size,required=needed,
                smallest=[active(m) for m in complete if m.bit_count()==size])


def run(args):
    prior.committed(*base.DATA,"rebuild")
    prior.frozen("SUBSETS222.md")
    src = prior.pins(*base.SRC,"subsets222.py","SUBSETS222.md","rebuild.json")
    sealed = {k:prior.check(k+".json") for k in (*base.PARTS,"eleven")}
    dense,sparse = base.merged(sealed)
    jobs = list(zip(sealed["eleven"]["packets"],dense["rows"]["fixed"],sparse,strict=True))
    contour = base.forecast198.BoundedContour.build(1.50,1216)
    require(1<=args.workers<=4 and tuple(base.P[11:15])==PRIMES,"Settings")
    order = MASKS if args.write else MASKS[::-1]
    with patch.object(base.forecast198,"P",base.P[:15]):
        cases = base.blind_map(lambda v:trial(v,contour,order),jobs,args)
    data = {k:prior.check(k+".json") for k in base.DATA if k not in sealed}
    arms = {str(m):base.grade(("subset",str(m)),[t[m] for t in cases],data) for m in order}
    old = prior.check("rebuild.json")["arms"]
    for m,arm in ((0,"late_fit11"),(15,"late_fit15")):
        require(arms[str(m)]==old[arm],"Endpoint drift")
    result = summarize(arms,len(cases))
    print(result,flush=True)
    prior.finish("subsets.json",src,args.write,arms=arms,n=len(cases),summary=result,
                 active={str(m):active(m) for m in MASKS},
                 scope="Exploratory finite wave synthesis only. Fixed late fit. "
                 "Zero omitted coefficients. The full score retains input-cell failures.")


if __name__=="__main__":
    with route():
        run(options(__doc__))
