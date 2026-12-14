"""Seal four final wave sums on one frozen profile list before any comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh synthesis224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band224 import scope, prior, version, preflight, require, options
from choose188 import blind_map, loan
import forecast198
from guard200 import abstain
from profile_compare220 import PARTS, SRC as PROFILES, merged
from shift212 import P

ARMS = ("prior","empty","prime37","full")
INPUT = (*PARTS,"eleven")
SRC = ("synthesis224.py","forecast198.py","gas196.py","choose188.py","guard200.py",
       "SUBSETS222.md","subsets222.py","../prime_observer.py",*PROFILES,
       *(k+".json" for k in INPUT))


class FixedGrid:
    # The last three arms have the same arguments to K at every term.
    def __init__(self,contour):
        self.contour = contour
        self.saved = None

    def scaled_k(self,grid,r):
        if self.saved is None:
            self.saved = grid,r,self.contour.scaled_k(grid,r)
        g,loc,values = self.saved
        require(loc==r and np.array_equal(grid,g),"Grid drift")
        return values


def predict(job,contour):
    i,packet,earlier,guide = job
    x,receipt = loan([v/1e6 for v in packet])
    require(guide["packet"]==i and earlier["fit"]["receipt"]==receipt,"Input order")
    if guide["abstained"]:
        require(earlier["abstained"],"Unpaired abstention")
        return {arm:abstain(receipt) for arm in ARMS}
    require(not earlier["abstained"] and receipt==guide["receipt"],"Different packet")
    raw = forecast198.forecast(x,earlier["fit"],contour)
    require(all(earlier[k]==raw[k] for k in ("b","triple","screen","ratios")),"Prior wave drift")
    w = np.array(guide["fit"]["weights"][:15])
    require(w.shape==(15,) and np.isfinite(w).all() and np.isfinite(guide["r"]),"Incomplete fit")
    fit = dict(receipt=receipt,wide=dict(r=guide["r"]))
    one = w.copy()
    one[12:] = 0
    cache = FixedGrid(contour)
    out = {"prior":earlier}
    for k,v in zip(ARMS[1:],(w[:11],one,w),strict=True):
        out[k] = dict(forecast198.forecast(v,fit,cache),abstained=False)
    return out


def run(args):
    preflight(args.write)
    prior.committed(*version.SEALED)
    data = {k:prior.check(k+".json") for k in INPUT}
    dense,sparse = merged(data)
    src = prior.pins(*SRC)
    require(tuple(P[11:15])==(37,41,43,47) and tuple(data["eleven"]["primes"])==tuple(P[:11])
            and 1<=args.workers<=4,"Settings")
    jobs = [(i,*row) for i,row in enumerate(zip(data["eleven"]["packets"],dense["rows"]["fixed"],
                                               sparse,strict=True))]
    contour = forecast198.BoundedContour.build(1.50,1216)
    with patch.object(forecast198,"P",P[:15]):
        bank = blind_map(lambda j:predict(j,contour),jobs,args)
    rows = {a:[t[a] for t in bank] for a in ARMS}
    require(rows["prior"]==dense["rows"]["fixed"],"Baseline drift")
    missing = [i for i,b in enumerate(bank) if b["prior"]["abstained"]]
    print("Packets",len(bank),"abstentions",missing,"four lists",ARMS)
    prior.finish("synthesis.json",src,args.write,rows=rows,abstained=missing,
                 added=dict(prior=[],empty=[],prime37=[37],full=[37,41,43,47]),
                 scope="Primary prime37. Eleven measured weights, no supplied location. "
                 "The last three waves use a shared updated location. Used is vector length including zeros.")


if __name__=="__main__":
    with scope():
        run(options(__doc__))
