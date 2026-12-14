"""Flag passing products whose last weight must move by more than two tolerances.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh warning224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q
import json

from band224 import prior, scope, path, preflight, require, options
from queue216 import merge
from shift212 import P, PROBES

E = Q(3,100)
KEYS = ("sparse","selection","queue","strategy","reach")
SRC = ("warning224.py","HEIGHT_TRANSFER224.md","Reachable.lean","REACH218.md","queue216.py",
       "reach218.py","shift212.py",*(k+".json" for k in KEYS))


def decision(x,menu):
    result = dict(status=menu["status"],warn=False,estimate=str(x))
    if menu["status"]!="pass":
        return result
    l,h = map(Q,menu["outer"]["bounds"])
    w = Q(menu["value"])
    require(l<=w<=h,"Witness outside possible range")
    dist = max(Q(0),l-x,x-h)
    require((h<x-2*E or l>x+2*E)==(dist>2*E),"Strict margin")
    return dict(result,warn=dist>2*E,possible=[str(l),str(h)],witness=str(w),distance=str(dist))


def run(args):
    preflight(args.write)
    prior.frozen("HEIGHT_TRANSFER224.md")
    src = prior.pins(*SRC)
    # Only saved forecasts. Never traverse comparison records or supplied trials.
    raw = {k:json.loads(prior.frozen(path(k+".json"))) for k in KEYS}
    sparse,choices = raw["sparse"]["rows"],raw["selection"]["rows"]
    for v in (raw["queue"],raw["strategy"]["arms"]["midpoint"]):
        sparse,choices = merge(v,sparse,choices)
    jobs = list(enumerate(zip(sparse,raw["reach"]["rows"],strict=True)))
    rows,skipped = [],[]
    for i,(s,v) in jobs if args.write else reversed(jobs):
        require(i==s["packet"]==v["packet"] and s["abstained"]==v["abstained"],"Order mismatch")
        if s["abstained"]:
            skipped.append(i)
            continue
        require(set(map(int,v["menu"]))==set(PROBES),"Partial menu")
        for p in PROBES:
            x = Q(s["fit"]["weights"][P.index(p)])
            d = decision(x,v["menu"][str(p)])
            rows.append(dict(packet=i,prime=p,submitted=v["chosen"]==p,**d))
    rows.sort(key=lambda r:(r["packet"],r["prime"]))
    require(len(rows)==10*(len(jobs)-len(skipped)),"Lost endpoint")
    counts = {}
    for k,group in (("primary",[r for r in rows if r["prime"]<=157]),
                    ("control",[r for r in rows if r["prime"]==163])):
        alerts = [[r["packet"],r["prime"]] for r in group if r["warn"]]
        counts[k] = dict(total=len(group),status=dict(Counter(r["status"] for r in group)),warnings=alerts)
        print(k,counts[k])
    prior.finish("warnings.json",src,args.write,rows=rows,abstentions=sorted(skipped),counts=counts,
                 scope="Exploratory warning before comparison. A strict .06 gap from every possible "
                       "last weight and a sufficient witness, conditional on guide containment and "
                       "the original estimate being within .03. Silent cases carry no guarantee.")


if __name__=="__main__":
    with scope():
        run(options(__doc__))
