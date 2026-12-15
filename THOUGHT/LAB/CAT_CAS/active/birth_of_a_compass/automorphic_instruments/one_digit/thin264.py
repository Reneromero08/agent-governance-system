"""Compare single removals with six re-priced alternatives before committing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh thin264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from prices264 import Family,SRC,D,UNIT,TARGET,AXES
from grade254 import load,check
from peel227 import need,lock,digest,save,encoded,mode

FILES = SRC+("thin264.py","CONTINUE264.md","refit264.json","refit264.py")


def sweep(model,start,scale,count):
    ids,rows = start["ids"],start["rows"]
    record = []
    best = dict(ids=ids,rows=rows,bill=start["bill"])
    failed = 0
    while len(ids)>48 and failed<3:
        rate = [F(s,sum(abs(t) for t in w) or 1) for s,w in zip(scale,rows,strict=True)]
        def cost(k):
            return sum(a*abs(w[k]) for a,w in zip(rate,rows,strict=True)),-ids[k]
        at = sorted(range(len(ids)),key=cost)[:count]
        proposals = []
        for k in at:
            keep = ids[:k]+ids[k+1:]
            new = model.propose(keep)
            bill = model.evaluate(keep,new)
            proposals.append((ids[k],keep,new,bill))
        drop,ids,rows,test = min(proposals,key=lambda r:(r[-1].get("upper",10**80),r[0]))
        record.append(dict(trials=[[j,b.get("upper"),digest(encoded(w))] for j,_,w,b in proposals],
                           lost=drop,bill=test))
        if test["passed"]:
            best = dict(ids=ids,rows=rows,bill=test)
            failed = 0
        else:
            failed += 1
        if failed or len(ids)%10==0:
            print("Alternatives",count,len(ids),test.get("upper"),flush=True)
    return dict(choices=count,scale=scale,trace=record,best=best)


def run():
    t = load("refit264.json")
    check(t["inputs"])
    start = t["selected"]
    model = Family()
    need(start["bill"]==model.evaluate(start["ids"],start["rows"]),"Start")
    arms = [sweep(model,start,s,k) for s,k in (([8,2,8,1,1],1),([32,1,32,1,1],6))]
    best = [a["best"] for a in arms]
    answer = min(best,key=lambda p:(len(p["ids"]),p["bill"]["upper"],p["ids"]))
    sizes = [len(p["ids"]) for p in best]
    summary = dict(sites=min(sizes),upper=answer["bill"]["upper"],sizes=sizes,
                   at_most_110=min(sizes)<=110,better=sizes[1]<sizes[0],
                   late=sum(j>=128 for j in answer["ids"]),
                   trials=sum(len(t["trials"]) for a in arms for t in a["trace"]))
    print("Smallest",summary,flush=True)
    return dict(arms=arms,summary=summary,selected=answer,unit=UNIT,axes=AXES,
                target=TARGET,grid=D,solver_fallbacks=model.failures)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in FILES}
    save("thin264.json",encoded(dict(inputs=src,**run())),write)
