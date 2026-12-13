"""Decide products on closed uncertainty disks and exhibit ambiguous targets with exact checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh disc214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
import json

from band214 import HERE, committed, finish, options, path, pins, require
from budget214 import LIMIT, RHO, norm2, pair
from shift212 import PROBES
from verify_shift212 import T, relative

SRC = ("disc214.py","DISC214.md","budget214.py","verify_shift212.py","shift212.py","sparse.json",
       "selection.json","budget.json","queue.json")


def classify(d2,r2,u2):
    # d is the center distance, r the open radius, u the closed radius.
    require(min(d2,r2,u2)>=0,"Invalid squared distance")
    a = r2-d2-u2
    b = d2-r2-u2
    if a>0 and a*a>4*d2*u2:
        return "inside"
    if b>=0 and b*b>=4*r2*u2:
        return "outside"
    return "open"


def geometry(p,w,b,uniform):
    scale = (1-T*T)/(1-b*b if uniform else 1)
    d2 = sum((scale*Q(x)-Q(y))**2 for x,y in zip(w,p,strict=True))
    return d2,T*T*norm2(p),(scale*b)**2*norm2(w)


def answer(bank,wave,radii,uniform,choice):
    require(len(wave)==len(radii)==7 and tuple(sorted(map(int,bank)))==PROBES,"Menu")
    cells = {p:[classify(*geometry(t,w,b,uniform)) for t,w,b in zip(v,wave,radii,strict=True)]
             for p,v in bank.items()}
    inside = [p for p in PROBES if all(c=="inside" for c in cells[str(p)])]
    outside = [p for p in PROBES if "outside" in cells[str(p)]]
    status = "pass" if inside else "fail" if len(outside)==len(PROBES) else "open"
    chosen = "pass" if choice in inside else "fail" if choice in outside else "open"
    return dict(cells=cells,inside=inside,outside=outside,menu=status,chosen=chosen)


def possible(bank,target):
    return [p for p in PROBES if all(relative(x,y)<T*T for x,y in zip(bank[str(p)],target,strict=True))]


def witness(bank,wave,choice):
    p = bank[str(choice)]
    j = max(range(7),key=lambda i:relative(p[i],wave[i]))
    a = complex(*wave[j])
    z = complex(*p[j])-a
    require(z!=0,"Coincident points")
    out = {}
    for sign,name in ((1,"toward"),(-1,"away")):
        t = list(wave)
        t[j] = pair(a+sign*2.25e-7*abs(a)*z/abs(z))
        radius = max(relative(x,y) for x,y in zip(wave,t,strict=True))
        require(radius<=LIMIT**2,"Witness outside the uniform disk")
        out[name] = dict(site=j,target=t,relative2=str(radius),passed=possible(bank,t))
    out["opposite"] = bool(out["toward"]["passed"])!=bool(out["away"]["passed"])
    return out


def decide(row,selection,budget):
    i = row["packet"]
    require(i==budget["packet"] and row["abstained"]==budget["abstained"]==(selection is None),"Admission")
    if row["abstained"]:
        return dict(packet=i,abstained=True)
    choice = selection["primary"]["choice"]
    w,bank = row["forecasts"]["primary"],row["products"]
    uniform = answer(bank,w,[LIMIT]*7,True,choice)
    radii = [RHO]*6+[Q(budget["candidates"]["157"]["b"])]
    site = answer(bank,w,radii,False,choice)
    trial = witness(bank,w,choice) if selection["primary"]["answers"]["quarter"]=="open" else None
    return dict(packet=i,abstained=False,choice=choice,uniform=uniform,site=site,
                radii=list(map(str,radii)),witness=trial)


def run(write):
    committed("budget")
    src = pins(*SRC)
    def raw(k):
        return json.loads((HERE/path(k+".json")).read_bytes())
    budget = raw("budget")
    rows = [decide(v,s,b) for v,s,b in zip(raw("sparse")["rows"],raw("selection")["rows"],
                                           budget["rows"],strict=True)]
    q = raw("queue")["addition"]
    supp = decide(q["sparse"],q["selection"],budget["supplement"]) if q else None
    for k in ("uniform","site"):
        print(k,Counter(v[k]["menu"] for v in rows if not v["abstained"]))
    for v in rows:
        if v.get("witness"):
            z = v["witness"]
            print(v["packet"],"toward",z["toward"]["passed"],"away",z["away"]["passed"],"site",v["site"]["menu"])
    print("Supplement",supp["site"]["menu"] if supp else None)
    finish("disc.json",src,write,rows=rows,supplement=supp,
           scope="Exact rational inclusion or separation on stored product points. Site radii require verification. "
                 "Witnesses live in the allowed uncertainty set, without an automorphic constraint.")


if __name__=="__main__":
    run(options(__doc__).write)
