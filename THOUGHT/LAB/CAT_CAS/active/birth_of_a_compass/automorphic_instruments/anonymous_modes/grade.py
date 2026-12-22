"""Growth and rank controls. All forecasts have already been made.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
"""
from collections import Counter
from reader import infer
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../prime_return").resolve()))
from base import *
import predict as ideals
S=load("sealed")
P=S["primes"]


def old_check(b,t):
    D,h=b["old"]
    H=next(r["H"] for r in load("../prime_return/forecast")+[load("../prime_return/odd_forecast")] if r["D"]==D)
    n=len(t["table"])
    e=n//H
    ideals.P=13 if D==4027 else 2
    q,xy,_=ideals.basis(D,H,e,h)
    readings=[ideals.local(D,h,H,e,q,p,xy)[0] for p in P]
    angles=[]
    for i in range(n):
        j,=[a for a in range(n) if all(abs(readings[k][a]*10**14-b["data"][k][i])<R(1)/2
                                        for k in range(len(P)))]
        angles.append(xy[j])
    for i,j in product(range(n),repeat=2):
        for k in [0,1]:
            z=angles[i][k]*angles[j][k]-angles[0][k]*angles[t["table"][i][j]][k]
            need(z.contains(0) and abs(z)<R("1e-30"),"torsor")
    return str(-D)


def score(b,t,qs,preds,first,extra):
    label=old_check(b,t) if "old" in b else "x".join(str(m) for q,m in b["spec"])
    n=len(t["table"])
    js=t["first"]
    need(sorted(b["target"])==P[14:] and sorted(b["cal"])==P[:14],"holdout")
    held=fail=flat=paid=ties=nontrivial=0
    err=R(0)
    cuts=[]
    for p,q,x,ys,ex in zip(b["target"],qs,preds,first,extra,strict=True):
        values=b["data"][P.index(p)]
        need([values[i] for i in js]==ys and len(x)==n,"initial")
        cuts.append([sorted(set(values),reverse=True).index(v) for v in values])
        asked=js[:]
        if q["next"] is not None:
            j=q["next"]
            need(values[j]==ex and j not in asked,"extra")
            hits=sum((R(v)*10**14).overlaps(R(ex,0.5)) for v in q["contenders"])
            need(hits==1 and q["count"]>1,"response")
            ties+=1
            asked.append(j)
        paid+=len(asked)
        for i in range(n):
            if i not in asked:
                held+=1
                nontrivial+=int(len(set(values))>1)
                flat+=int(abs(values[0]-values[i])<=10**6)
                diff=(abs(R(x[i])-R(values[i])/10**14)+R("5e-15")).upper()
                err=max(err,diff)
                fail+=int(not diff<R("1e-8"))
    second=infer(cuts)
    return dict(name=label,rows=n,initial=js,ambiguities=ties,paid=paid,held=held,
                nonconstant=nontrivial,miss=fail,flat=flat,worst=float(err),
                disjoint_observer=second is not None and second["table"]==t["table"],
                plain=t["plain"],raw=t["raw"],shuffled=t["shuffled"])


records=[score(*x) for x in zip(S["banks"],*(load(f) for f in
          ["laws","questions","forecasts","initial","extra"]),strict=True)]
for name,old in [("twists",False),("transfer",True)]:
    a=[r for r in records if r["name"].startswith("-")==old]
    print(name,{k:sum(r[k] for r in a) for k in ["rows","paid","held","nonconstant",
          "miss","flat","ambiguities","disjoint_observer","plain"]},max(r["worst"] for r in a))
    for r in a:
        print(*[r[k] for k in ["name","paid","held","flat","ambiguities","disjoint_observer"]])
save("score",records)
need(not any(r["miss"] for r in records),"miss")
