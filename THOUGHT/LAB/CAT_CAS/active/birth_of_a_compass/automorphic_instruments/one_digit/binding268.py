"""Cross every archived spectral seed with the anonymous, frozen fits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state
"""
from fractions import Fraction as F
from flint import arb, ctx
from grade254 import load
from sample242 import seeds
from posterior260 import lift,NS,Z
from invert268 import k,amplitude,down,up,DIALS,UNIT
from peel227 import need,mode,encoded,save


def run():
    ctx.prec,ctx.threads=224,1
    q=load("posterior260.json")["rows"]
    norms=[5]+list(NS)
    scale=[(arb(m)/5)**3*(arb(m)/5).sqrt()/Z for m in norms]
    rows=[[a*b for a,b in zip(scale,[Z]+lift(row["x"]),strict=True)] for row in q]
    need(len(q)==76==len({row["input"] for row in q}),"Anonymous inputs")
    labels=seeds()
    decisions=[]
    for j,r in enumerate(map(F,labels)):
        tests=[]
        alive=list(range(len(q)))
        for y in DIALS:
            if len(alive)<2:
                break
            window=[y] if y==1 else [y,1/y]
            basis=[[amplitude(m,t)*k(m,t,r) for m in norms] for t in window]
            scores={}
            for i in alive:
                terms=[v*w for b in basis for v,w in zip(rows[i],b,strict=True)]
                mass=sum(map(abs,terms))
                need(mass>0,"Zero mass")
                d=abs(sum(terms))/mass
                scores[i]=[max(0,down(d*UNIT)),up(d*UNIT)]
            best=min(scores,key=lambda i:scores[i][1])
            if len(scores)>1 and not all(scores[best][1]<a for i,(a,b) in scores.items() if i!=best):
                best=None
            alive=[i for i in alive if scores[i][0]<=UNIT//10000]
            tests.append(dict(y=str(y),candidates=len(scores),kept=alive,best=best,
                              scores={str(i):scores[i] for i in scores if i in alive or y!=1},
                              touches=sum(lo<=UNIT//10000<=hi for lo,hi in scores.values())))
        decisions.append(tests)
        if j%16==15:
            print("tested",j+1,flush=True)
    # No ground-truth binding enters the reader above.
    ref=load("truth260.json")["rows"]
    need(all(x["input"]==y["input"] for x,y in zip(ref,q,strict=True)),"Row drift")
    key=[x["id"] for x in ref]
    need(sorted(key)==list(range(76)),"Keys")
    archive=load("archive268.json")["diagnostic"]["rows"]
    for j,t in enumerate(decisions):
        need(t[0]["scores"][str(key.index(j))]==archive[j]["matched"],"Matched check")
    summary=[]
    for h,y in enumerate(DIALS):
        sets=[[key[i] for i in steps[min(h,len(steps)-1)]["kept"]] for steps in decisions]
        summary.append(dict(y=str(y),tested=sum(steps[h]["candidates"] for steps in decisions if len(steps)>h),
                            false=sum(i!=j for j,row in enumerate(sets) for i in row),
                            true=sum(j in row for j,row in enumerate(sets)),
                            isolated=sum(row==[j] for j,row in enumerate(sets)),
                            touches=sum(steps[h]["touches"] for steps in decisions if len(steps)>h)))
    return dict(keys=key,ticks=UNIT,decisions=decisions,summary=summary,
                nearest=sum(t[0]["best"]==key.index(j) for j,t in enumerate(decisions)))


if __name__=="__main__":
    out=run()
    print(out["summary"],out["nearest"])
    save("binding268.json",encoded(out),mode())
