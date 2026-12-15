"""Repeat the same forecasts with tighter independent product enclosures and keep both verdicts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh regrade256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from pathlib import Path
import grade256 as first
from grade256 import need,digest,lock,encoded,mode,save,load,check,GRID


def intersect(a,b):
    lo,hi = max(a[0],b[0]),min(a[1],b[1])
    need(lo<=hi,"Even enclosure conflict")
    return [lo,hi]


def refine():
    native = first.references()
    old = {r["id"]:r for f in first.REFS for r in load(f)["rows"]}
    table = load("lower256.json")
    check(table["inputs"])
    need(table["modes"]==load(first.REFS[0])["modes"] and len(table["rows"])==16,"Study")
    for i,b in enumerate(table["rows"]):
        a = old[i]
        need(i==b["id"] and a["seed"]==b["seed"],"Level binding")
        intersect(a["anchor"],b["anchor"])
        for x,y in zip(a["coefficients"],b["coefficients"],strict=True):
            intersect(x,y)
        for row in b["inputs_to_intersection"]:
            for pair,raw in zip(b["weights"],row,strict=True):
                need(intersect(pair,raw)==pair,"Missing independent product")
        native[i] = [intersect(q,z) for q,z in zip(a["weights"],b["weights"],strict=True)]
    return native


def run():
    refs = refine()
    prior = load("grades256.json")
    check(prior["inputs"])
    original = first.references
    try:
        first.references = lambda: refs
        rows = first.panel()
    finally:
        first.references = original
    for a,b in zip(prior["rows"],rows,strict=True):
        need(a["id"]==b["id"] and a["method"]==b["method"],"Reordering")
        if a["id"]>=16:
            need(encoded(a)==encoded(b),"Change beyond lower grid")
        for key,v in a["trials"].items():
            for name,t in v.items():
                for f in ("action","point","bits","readings"):
                    need(t[f]==b["trials"][key][name][f],"Changed purchase")
        for k in first.POLICIES:
            t = a["safety"][k]["state"]
            need(t=="open" or t==b["safety"][k]["state"],"Lost decision")
    totals = first.summary(rows)
    return dict(rows=rows,totals=totals)


if __name__=="__main__":
    writing = mode()
    pins = {f:digest(lock(f)) for f in ("grades256.json","grade256.py","lower256.json",
            "lower256.py","sealed256.json","prices256.json","cosine256_0.json","cosine256_1.json")}
    pins["regrade256.py"] = digest(Path(__file__).read_bytes())
    data = run()
    for m,r in data["totals"].items():
        print(m,r["clean"],r["bad"])
        for k in first.POLICIES:
            v = r[k]
            print(k,v["safety"],v["random"]["states"],v["random"]["bits"],v["charge"])
    save("regrade256.json",encoded(dict(inputs=pins,**data)),writing)
