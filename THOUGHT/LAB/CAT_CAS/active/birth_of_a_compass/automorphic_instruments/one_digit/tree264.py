"""Propose conditional covers for one all-baseline path on any queried sites.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tree264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from attacks264 import model,small,point,GRID
from peel227 import lock,need,digest,encoded,mode,save

SRC = ("tree264.py","TREE264.md","WALL264.md","attacks264.py","prices264.py",
       "sites262.py","offer262.py","double261.py","peel227.py")
LIMIT = 384


def blocks(values,n):
    return [values[len(values)*i//n:len(values)*(i+1)//n] for i in range(n)]


def run():
    A,obj = model()
    bank,counts,failures = {},[],[]
    cache = {}
    def witness(P):
        if P in bank:
            return bank[P]
        if len(bank)>=LIMIT:
            return None
        if len(bank)%20==0:
            print("New nodes",len(bank),flush=True)
        choices,log = [],[]
        for k in (0,1,15,2,14):
            x = small(A,obj[k],P)
            if x is None:
                log.append([k,None])
                continue
            q = point(A,k,x)
            R = q.pop("exception")
            need(len(R)>0 and P.isdisjoint(R),"Proposal collision")
            log.append([k,len(R)])
            choices.append((len(R),k,q,R))
            if len(R)<10:
                break
        index = len(bank)
        chosen = min(choices) if choices else None
        row = dict(node=index,granted=len(P),prices=log)
        if chosen is None:
            bank[P] = None
        else:
            size,k,q,R = chosen
            row.update(size=size,witness=q)
            bank[P] = (index,R)
        counts.append(row)
        return bank[P]

    def prove(P,depth):
        key = (P,depth)
        if key in cache:
            return cache[key]
        w = witness(P)
        if not w:
            return None
        index,R = w
        if depth==1:
            return dict(node=index,next=[])
        # A verified exception superset may include some times at
        # which this witness in fact also fits. They are granted.
        for cut in (2,4,8):
            if cut>len(R) and cut//2>=len(R) and cut>2:
                break
            subs = []
            for group in blocks(R,min(cut,len(R))):
                sub = prove(P.union(group),depth-1)
                if sub is None:
                    failures.append([index,depth,cut,len(subs)])
                    break
                subs.append(sub)
            else:
                answer = dict(node=index,next=subs)
                cache[key] = answer
                return answer
        cache[key] = None
        return None

    trials = []
    for d in (5,6,7):
        result = prove(frozenset(),d)
        trials.append(dict(d=d,tree=result,budget_used=len(bank)))
        print("Proposed depth",d,bool(result),len(bank),flush=True)
        if result is None:
            break
    return dict(trials=trials,trace=counts,failed=failures,limit=LIMIT,grid=GRID)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("tree264.json",encoded(dict(inputs=src,**run())),write)
