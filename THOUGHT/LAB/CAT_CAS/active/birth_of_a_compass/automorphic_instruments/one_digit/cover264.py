"""Check coverage of the exact conditional exception sets with independent interval costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cover264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import numpy as np
from wall264 import bank,certify,guards,Frame,UNIT,GRID,SRC as EARLIER
from grade254 import load,check
from peel227 import lock,need,mode,digest,encoded,save

SRC = EARLIER+("TREE264.md","cover264.py","tree264.py","tree264.json","wall264.json",
               "challenge263.json")


def price(A,f,q):
    v,h = q["point"][:-1],q["point"][-1]
    need(all(type(t)==int for t in [*v,h]) and len(v)==139 and
         max(map(abs,v))<=GRID and abs(h)<=143*GRID,"Integer range")
    # Exact integer partition for verification. No floating
    # projection or constraint search is repeated here.
    raw = abs(A@np.array(v,dtype=np.int64)+GRID*h)
    R = np.flatnonzero(raw>(GRID**2*99998//100000)).tolist()
    test = certify(f,A,dict(q,exception=R),True)
    need(R and set(test["exception"])<=set(R),"Unaccounted site")
    return R,test


def run():
    t,w = load("tree264.json"),load("wall264.json")
    check(t["inputs"])
    check(w["inputs"])
    f = Frame()
    A = bank(f)
    need(w["charges"]==guards() and digest(A.astype("<i8").tobytes())==w["integer_bank"],
         "Common tape bank")
    receipts = []
    known = {}
    def prove(node,P):
        i = node["node"]
        if i not in known:
            row = t["trace"][i]
            need(row["node"]==i,"Node")
            R,r = price(A,f,row["witness"])
            receipts.append(dict(node=i,count=len(R),block=digest(encoded(R)),lower=r["lower"],
                                 direct=r["direct"],midpoints=r["midpoints"],
                                 passed=r["passed"],max_safe=r["max_safe"]))
            known[i] = R,r["passed"]
        R,valid = known[i]
        need(P.isdisjoint(R),"Charged site already granted")
        sub = node["next"]
        if not sub:
            return int(valid),1,1
        # Reconstruct every child grant and test exact coverage.
        cut = len(sub)
        sets = [set(R[k*len(R)//cut:(k+1)*len(R)//cut]) for k in range(cut)]
        need(all(sets) and set.union(*sets)==set(R),"No cover")
        checks = [prove(s,P|b) for s,b in zip(sub,sets,strict=True)]
        return (int(valid)+min(k[0] for k in checks),1+sum(k[1] for k in checks),
                sum(k[2] for k in checks))
    costs = []
    for trial in t["trials"]:
        p = trial["tree"]
        if p is None:
            costs.append(dict(target=trial["d"],incomplete=True))
        else:
            d,n,l = prove(p,set())
            costs.append(dict(target=trial["d"],depth=d,total=n,leaves=l,passed=d==trial["d"]))
    valid = [r["depth"] for r in costs if r.get("passed")]
    best = max(valid+[w["summary"]["minimum"]])
    s = dict(lower=best,met_five=best>=5,unique=len(known),
             verified=sum(int(r["passed"]) for r in receipts),
             direct=sum(int(r["direct"]["pass_direct"]) for r in receipts),
             direct_min=min((r["direct"]["lower"] for r in receipts if r["direct"]["pass_direct"]),default=None),
             smallest=min([r["lower"] for r in receipts],default=None))
    print("Conditional proof",s,costs,flush=True)
    return dict(summary=s,proofs=costs,receipts=receipts,unit=UNIT)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("cover264.json",encoded(dict(inputs=src,**run())),write)
