"""Separate the saved pilot forecasts from a retrospective calibration of depths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh settle257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from pathlib import Path
from grade257 import (PRIMES,REFS,ARMS,POLICIES,check,load,report,panel,need,
                      lock,mode,digest,save,encoded)
from regrade257 import invariant,intersect
from resolve257 import chosen,grid,MODES

FILES = tuple(f"resolve257_{g}.json" for g in range(3))
SOURCE = ("resolve257.py","regrade257.py","regrade257.json","grade257.py",*FILES)


def final_boxes():
    targets = chosen()
    ref,_ = intersect()
    old = {r["id"]:r for name in REFS for r in load(name)["rows"]}
    for g,f in enumerate(FILES):
        v = load(f)
        check(v["inputs"])
        need(v["modes"]==list(map(list,MODES)),"Modes")
        for i,a in zip(targets[g::3],v["rows"],strict=True):
            m,q,h = grid(a["seed"])
            need(i==a["id"] and old[i]["seed"]==a["seed"] and
                 a["grid"]==[m,q,list(h)],"Binding")
            for p in PRIMES:
                v0,v1 = (x["primes"][str(p)] for x in (old[i],a))
                for (l,r),(u,w) in zip(v0["coefficients"],v1["coefficients"],strict=True):
                    need(max(l,u)<=min(r,w),"Different coefficient")
                for j,(l,r) in enumerate(v1["weights"]):
                    need(all(b[j][0]<=l<=r<=b[j][1] for b in v1["inputs_to_intersection"]),
                         "Product")
                    u,w = ref[i][p][j]
                    ref[i][p][j] = [max(l,u),min(r,w)]
                    need(max(l,u)<=min(r,w),"Empty joint box")
    return ref,targets


def settle():
    old = load("regrade257.json")
    check(old["inputs"])
    ref,selection = final_boxes()
    # Regrade the same 380 requests. No change to the observer.
    result = report(panel(ref))
    audit = invariant(old["rows"],result["rows"])
    for p in map(str,ARMS):
        a,b = (record["summary"][p] for record in (old,result))
        need(all(b[k]["safety"]==a[k]["safety"] for k in POLICIES),"Policy drift")
    return dict(refined=selection,audit=audit,**result)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SOURCE}
    src["settle257.py"] = digest(Path(__file__).read_bytes())
    save("settle257.json",encoded(dict(inputs=src,**settle())),write)
