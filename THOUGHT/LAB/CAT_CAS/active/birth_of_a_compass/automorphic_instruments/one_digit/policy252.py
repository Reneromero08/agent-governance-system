"""Compare tape-based precision budgets with a retrospective dyadic minimum.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh policy252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from pathlib import Path
import json

from audit252 import audit,refined57
from grade252 import score
from peel227 import digest,encoded,lock,mode,need,save
from precision252 import LIMIT,Reader

FILES = ("precision252.py","audit252.py","audit252.json","precision252.json",
         "grades252.json","sealed252.json","dense251.txt")


def replay():
    forecasts = json.loads(lock("sealed252.json"))["rows"]
    grades = json.loads(lock("grades252.json"))["rows"]
    tape = [list(map(int,row.split())) for row in lock("dense251.txt").splitlines()]
    checked = json.loads(lock("audit252.json"))["rows"]
    old = json.loads(lock("precision252.json"))["rows"]
    fixed = refined57()
    out = []
    for i,(f,g,x,y,z) in enumerate(zip(forecasts,grades,tape,checked,old,strict=True)):
        r = {p:Reader(p,x) for p in (13,17,29)}
        # Select using the same .018 sensitivity budget, no row labels
        # or references here. This is a replay rule on clean stored tapes.
        bits = max(r[p].cost() for p in (17,29))
        common = max(bits,r[13].cost())
        need(common==z["bits"],"Changed selector")
        upper = max(score(r[p].bound(bits),g[str(p)]["reference"],True)["worst"]
                    for p in (17,29))
        need(upper<=LIMIT,"Blind precision rule")
        best = y["extra"]
        entries = y["scores"]
        all_depth = best
        all_max = max(v["bound"] for v in entries.values())
        if all_max>LIMIT:
            # A new lower witness is necessary for adding the comparator.
            all_depth += 1
            test = audit(13,x,f["terms"]["13"]["primary"]["pair"],
                         g["13"]["reference"],all_depth)
            need(test["one_less"]["full"]>LIMIT,"Missing comparator lower witness")
            all_max = max(test["bound"],entries["17"]["bound"],entries["29"]["bound"])
        need(all_max<=LIMIT and all_depth<=common and best<=bits,"Invalid optimum")
        worst = max(entries[p]["bound"] for p in ("17","29"))
        lower = max(entries[p]["one_less"]["full"] for p in ("17","29")) if best else None
        # Independent corroboration of the secant bound near the decision
        # point with the earlier square-residual argument.
        square = max(score(r[p].bound(best),fixed[p] if i==57 else
                           g[str(p)]["reference"],True)["worst"] for p in (17,29))
        need(square<=LIMIT and worst<=LIMIT and (not best or lower>LIMIT),"Witness gap")
        out.append(dict(level=i,anchor=z["results"]["17"]["x"],choice=bits,upper=upper,
                        floor=best,one_less=lower,secant=worst,square=square,
                        all_choice=common,all_floor=all_depth,all_max=all_max))
    return out


def run(write):
    rows = replay()
    info = {}
    for key in ("choice","floor","all_choice","all_floor"):
        info[key] = dict(digits=sum(r[key] for r in rows),
                         levels=sum(r[key]>0 for r in rows),max=max(r[key] for r in rows))
    print(info)
    print("Worst bounds",{k:max(r[k] for r in rows) for k in ("upper","secant","square","all_max")})
    sources = {k:digest(lock(k)) for k in FILES}
    sources["policy252.py"] = digest(Path(__file__).read_bytes())
    save("policy252.json",encoded(dict(inputs=sources,counts=info,rows=rows)),write)


if __name__=="__main__":
    run(mode())
