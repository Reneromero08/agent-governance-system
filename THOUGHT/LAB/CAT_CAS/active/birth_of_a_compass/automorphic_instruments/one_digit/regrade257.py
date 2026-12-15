"""Adjudicate unchanged purchases on the width-selected even inversions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh regrade257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from pathlib import Path

from grade257 import (GROUPS,PRIMES,MODES,SIG,ARMS,REFS,POLICIES,PATTERNS,check,load,
                      references,report,panel,need,lock,mode,digest,save,encoded)
from narrow257 import WIDTH,select,lower

ADDED = tuple(f"narrow257_{g}.json" for g in range(GROUPS))
SOURCE = ("narrow257.py","grade257.py","grades257.json",*ADDED,*REFS)


def intersect():
    ref = references()
    chosen = []
    for g,f in enumerate(ADDED):
        v = load(f)
        check(v["inputs"])
        need(v["modes"]==list(map(list,MODES)) and v["trigger"]==WIDTH,"Reference scope")
        old = [r for r in load(REFS[g])["rows"] if select(r)]
        for a,b in zip(old,v["rows"],strict=True):
            i = a["id"]
            chosen.append(i)
            m,k,h = lower(a["seed"])
            need(i==b["id"] and b["seed"]==a["seed"] and b["grid"]==[m,k,list(h)],"Grid")
            for p in PRIMES:
                x,y = (t["primes"][str(p)] for t in (a,b))
                for field in ("weights","coefficients"):
                    for (l,r),(u,vv) in zip(x[field],y[field],strict=True):
                        need(max(l,u)<=min(r,vv),f"Incompatible {i} {p} {field}")
                left,right = x["anchor"],y["anchor"]
                need(max(left[0],right[0])<=min(left[1],right[1]),"Anchor")
                for both in y["inputs_to_intersection"]:
                    for (l,r),(u,vv) in zip(y["weights"],both,strict=True):
                        need(u<=l<=r<=vv,"Escaped reference")
                ref[i][p] = [[max(l,u),min(r,vv)] for (l,r),(u,vv)
                             in zip(x["weights"],y["weights"],strict=True)]
    need(len(set(chosen))==len(chosen),"Duplicate")
    return ref,sorted(chosen)


def invariant(old,new):
    counts = Counter()
    def keep(a,b):
        need(a=="open" or a==b,"Lost verdict")
        counts[a+" to "+b] += 1
    for x,y in zip(old,new,strict=True):
        need(x["id"]==y["id"] and x["span"]==y["span"],"Pilot")
        for p in map(str,ARMS):
            for k in POLICIES:
                a,b = x["judge"][p][k],y["judge"][p][k]
                keep(a["state"],b["state"])
                need(a["choices"].keys()==b["choices"].keys(),"New setting")
                for z in PATTERNS:
                    u,v = a["trials"][z],b["trials"][z]
                    need(all(u[c]==v[c] for c in ("s","b","ordered")),"Prediction drift")
                    keep(u["state"],v["state"])
                    keep(u["reverse"],v["reverse"])
            for s in map(str,SIG):
                a,b = x["cost"][p][s],y["cost"][p][s]
                need(b["lower"]>=a["lower"] and (b["upper"] if b["upper"] is not None else 21)
                     <=(a["upper"] if a["upper"] is not None else 21),"Non-nested price")
                if p!="0":
                    need(a["point"]==b["point"],"Clean center")
                    keep(a["clean"]["state"],b["clean"]["state"])
    return dict(counts)


def run():
    old = load("grades257.json")
    check(old["inputs"])
    ref,selection = intersect()
    result = report(panel(ref))
    audit = invariant(old["rows"],result["rows"])
    return dict(selected=selection,audit=audit,**result)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SOURCE}
    src["regrade257.py"] = digest(Path(__file__).read_bytes())
    save("regrade257.json",encoded(dict(inputs=src,**run())),write)
