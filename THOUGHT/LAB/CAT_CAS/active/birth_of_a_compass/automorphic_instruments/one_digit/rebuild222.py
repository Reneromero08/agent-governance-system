"""Separate the effect of updating the spectral parameter from replacing the eleven rounded weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rebuild222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from math import sqrt
from unittest.mock import patch

import numpy as np

from band222 import prior, route, options, require
from choose188 import blind_map, loan
from counts192 import audit
from enclose import Sine, isolate
import forecast198
from forecast194 import decide
from profile_compare220 import merged, PARTS, SRC as PROFILES
from shift212 import P
from strict_match import signature_ok
from verify_shift212 import T, relative

ARMS = tuple(product(("early","late"),("rounded","fit11","fit15")))
DATA = (*PARTS,"eleven","primary","profile_fourths","profile_matches","direct","waves")
SRC = ("rebuild222.py","REBUILD222.md","forecast198.py","forecast194.py","gas196.py","counts192.py",
       "verify_shift212.py","choose188.py","../prime_observer.py","../hardening/strict_match.py",
       *PROFILES,*(k+".json" for k in DATA))


class Cache:
    # The grid depends on location, not on which coefficients multiply it.
    def __init__(self,contour):
        self.saved = {}
        self.contour = contour

    def scaled_k(self,grid,r):
        if r not in self.saved:
            self.saved[r] = grid,self.contour.scaled_k(grid,r)
        orig,values = self.saved[r]
        require(np.array_equal(orig,grid),"Grid drift")
        return values


def trial(job,contour):
    packet,b,s = job
    x,receipt = loan([v/1e6 for v in packet])
    require(receipt==b["fit"]["receipt"]==s["receipt"] and not s["abstained"],"Unpaired forecasts")
    weights = s["fit"]["weights"]
    w = dict(rounded=x,fit11=np.array(weights[:11]),fit15=np.array(weights[:15]))
    radii = dict(early=b["fit"]["wide"]["r"],late=s["r"])
    cache = Cache(contour)
    out = {}
    for j,k in ARMS:
        fit = dict(receipt=receipt,wide=dict(r=radii[j]))
        f = forecast198.forecast(w[k],fit,cache)
        if j=="early" and k=="rounded":
            require(all(f[n]==b[n] for n in ("b","triple","ratios","screen","used")),"Dense baseline drift")
        out[j,k] = f
    return out


def grade(arm,bank,data):
    waves = data["waves"]["forms"]
    matches = decide([w["first_three"] for w in waves],[p["triple"]["roots"] for p in bank])
    assigned = {j:waves[k]["index"] for k,j in matches["pairs"]}
    if arm==ARMS[0]:
        require(matches==data["profile_matches"]["matches"]["fixed"],"Assignment drift")
    fourths = [isolate(Sine(p["b"]),p["screen"],4) for p in bank]
    if arm==ARMS[0]:
        require(fourths==data["profile_fourths"]["rows"]["fixed"],"Fourth drift")
    ok = [j for j,t in enumerate(bank) if not t["screen"]["unresolved"] and "failed" not in fourths[j]]
    tests = audit([bank[j] for j in ok],[fourths[j] for j in ok])
    refs = {v["index"]:v for v in data["direct"]["forms"]}
    rows = []
    for i,(f,q,base) in enumerate(zip(bank,fourths,data["primary"]["rows"],strict=True)):
        idx = base["index"]
        require(base["packet"]==i,"Unaligned packet")
        e = None
        if signature_ok(q["roots"],4):
            e = max(abs(Q(str(q["roots"][3]))-Q(t["zeros"][3])) for t in refs[idx]["searches"])
        gas = max(relative(x,t) for mesh in refs[idx]["ratios"] for x,t in zip(f["ratios"],mesh,strict=True))
        match = assigned.get(i)==idx
        nodes = match and i in ok and e is not None and e<=Q(1,1000)
        dense = gas<T*T
        full = nodes and dense and base["clean"] and base["valid"] and base["weight"]["through157"]
        if arm==ARMS[0]:
            require((match,nodes,dense,full)==tuple(base[k] for k in ("match","nodes","dense","full")),
                    "Baseline label drift")
        rows.append(dict(packet=i,index=idx,match=match,settled=i in ok,nodes=nodes,dense=dense,full=full,
                         fourth=str(e) if e is not None else None,gas2=str(gas),joint=nodes and dense,
                         roots=q["roots"],readings=f["ratios"],r=f["fit"]["wide"]["r"],
                         signal=sha256(np.array(f["b"],dtype="<i8").tobytes()).hexdigest()))
    fields = ("match","settled","nodes","dense","joint","full")
    failed = {k:[r["packet"] for r in rows if not r[k]] for k in fields}
    counts = {k:len(rows)-len(v) for k,v in failed.items()}
    maximum = max((Q(r["fourth"]) for r in rows if r["fourth"] is not None),default=None)
    ppm = 1e6*sqrt(max(float(Q(r["gas2"])) for r in rows))
    print(arm,counts,"worst fourth",float(maximum) if maximum is not None else None,"ppm",ppm,flush=True)
    return dict(rows=rows,counts=counts,failed=failed,maximum=str(maximum),ppm=ppm,audit=tests,matches=matches)


def run(args):
    prior.committed(*DATA)
    prior.frozen("REBUILD222.md")
    src = prior.pins(*SRC)
    sealed = {k:prior.check(k+".json") for k in (*PARTS,"eleven")}
    dense,sparse = merged(sealed)
    jobs = list(zip(sealed["eleven"]["packets"],dense["rows"]["fixed"],sparse,strict=True))
    contour = forecast198.BoundedContour.build(1.50,1216)
    require(1<=args.workers<=4 and P[14]==47,"Settings")
    with patch.object(forecast198,"P",P[:15]):
        cases = blind_map(lambda v:trial(v,contour),jobs,args)
    data = {k:prior.check(k+".json") for k in DATA if k not in sealed}
    arms = {"_".join(a):grade(a,[t[a] for t in cases],data) for a in (ARMS if args.write else reversed(ARMS))}
    prior.finish("rebuild.json",src,args.write,arms=arms,n=len(cases),
                 scope="Exploratory after grading. All combinations see the same transmitted inputs. "
                 "Reconstruction hashes are signed 64-bit little-endian samples. No primary credit changed.")


if __name__=="__main__":
    with route():
        run(options(__doc__))
