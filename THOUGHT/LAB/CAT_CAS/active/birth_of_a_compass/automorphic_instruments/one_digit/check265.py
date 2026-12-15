"""Verify all new masks, recompute rounded credits and debit the fractional cover.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh check265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from pack265 import starter,charges,SRC as BASE
from judge265 import Frame,integer,evaluate,mask
from grade254 import load,check
from peel227 import lock,need,digest,encoded,save,mode

SRC = BASE+("check265.py","pack265.json")


def extract(A,t):
    groups = list(starter(A))
    need(len(groups)==t["initial"],"Original bank")
    return groups


def rows(A,t,base,arm,invalid=()):
    results = list(base)
    refs = t["arms"][arm]["refs"]
    for owner,i in refs[len(base):]:
        p = t["trials"][i]
        need(arm==owner==p["arm"] and p["i"]==i and p["added"],"Binding")
        if i in invalid:
            continue
        points = mask(A,p["q"]["point"])
        need(digest(encoded(points))==p["mask"],"Mask")
        results.append(tuple(points))
    need(len(set(results))==len(results),"Duplicate")
    return results


def confirmed(A,t,d,arm="active"):
    check(d["inputs"])
    base = extract(A,t)
    return rows(A,t,base,arm,set(d["invalid"]))


def run():
    t = load("pack265.json")
    check(t["inputs"])
    f = Frame()
    A = integer(f)
    before = digest(A.tobytes())
    base = extract(A,t)
    invalid,proofs,progress = [],[],[]
    for p in t["trials"]:
        if p["added"]:
            s,w = evaluate(f,A,p["q"])
            need(w["mask"]==p["mask"] and not set(p["guard"]).intersection(s),"Protection")
            if not w["ok"]:
                invalid.append(p["i"])
            proofs.append(dict(index=p["i"],**w))
    def bill(g,refs,r):
        y = dict(r["y"])
        x = dict(r["x"])
        need(all(type(q)==int and 0<=k<10240 and q>0 for k,q in x.items()),"Dual")
        chosen = [i for i,(name,j) in enumerate(refs[:len(g)])
                  if name not in ("active","uniform") or j not in invalid]
        q = charges([g[i] for i in chosen],[y.get(i,0) for i in chosen],x)
        need(invalid or q==r["ledger"],"Price")
        return q
    arms = {}
    for arm,b in t["arms"].items():
        g = rows(A,t,base,arm)
        refs = b["refs"]
        p = bill(g,refs,b["final"])
        arms[arm] = dict(groups=len(g),terms=len(b["final"]["y"]),**p)
        if arm=="active":
            initial = bill(base,refs,b["before"])
            for r in t["trace"]:
                progress.append(bill(g[:r["n"]],refs,r))
    active,control = arms["active"],arms["uniform"]
    s = dict(initial=initial,arms=arms,stronger=F(active["lower"])>F(initial["upper"]),
             better=F(active["lower"])>F(control["upper"]),seven=active["necessary"]>=7,
             accepted=len(proofs)-len(invalid),refused=len(invalid))
    print("Verified prices",s,flush=True)
    need(before==digest(A.tobytes()),"Restore")
    return dict(summary=s,proofs=proofs,invalid=invalid,progress=progress)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("check265.json",encoded(dict(inputs=src,**run())),write)
