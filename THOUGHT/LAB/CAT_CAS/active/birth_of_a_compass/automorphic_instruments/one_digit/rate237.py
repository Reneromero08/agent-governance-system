"""Audit quantized individual x projections after clipping each strip by the row box.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rate237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from fractions import Fraction as Q
from math import floor,ceil
from itertools import product
from functools import lru_cache
from bound235 import load,pins
from blind236 import packets
from common236 import prepare,overlap
from read236 import P,zlist,UNIT
from read235 import reverse
from witness236 import vertices
from peel227 import save,mode,need,encoded


def frames(entry,opts,readers,pressure,sign):
    a,xs,ys,choice = prepare(entry,readers,opts,pressure)
    if sign==-1:
        xs,ys = list(map(reverse,xs)),list(map(reverse,ys))
    rectangles = {}
    for i,p in enumerate(P):
        for j,align in enumerate(P):
            rect = tuple((overlap(xs[k],a[r][0]),overlap(ys[p[k]],a[r][1]))
                         for k,r in enumerate(align))
            if all(l<=u for row in rect for l,u in row):
                rectangles[6*i+j] = rect
    obs = []
    for opt,bank in zip(opts,entry[3],strict=True):
        e = opt["cap"]*UNIT
        obs.append(tuple((opt["c"],sign*v-e,sign*v+e) for v in zlist(bank,opt,pressure)))
    return rectangles,obs,list(choice)


@lru_cache(maxsize=2048)
def choices(rect,obs):
    return [tuple(obs[j] for j in p) for p in P if
            all(vertices(r,(obs[j],)) for r,j in zip(rect,p,strict=True))]


@lru_cache(maxsize=4096)
def axis(rect,line):
    pts = vertices(rect,(line,))
    return tuple((min(v),max(v)) for v in zip(*pts))


def outer(interval,b):
    # 2^b values on each endpoint alphabet. Include both extreme singletons.
    l,u = interval
    step = Q(8,1<<b)
    lo = min(4-step,floor(l/step)*step)
    hi = max(-4+step,ceil(u/step)*step)
    need(-4<=lo<=l<=u<=hi<=4,"Envelope")
    return lo,hi


def meet(a,b):
    return a[0]<=b[1] and b[0]<=a[1]


@lru_cache(maxsize=4096)
def row_cost(box,f,g):
    (x,y),(u,v) = axis(box,f),axis(box,g)
    def first(both):
        # First precision at which this particular match is impossible.
        for bit in range(1,17):
            if not meet(outer(x,bit),outer(u,bit) if both else u):
                return bit
        return 17
    return (first(True),first(False),int(meet(x,u)),int(meet(x,u) and meet(y,v)),
            int(bool(vertices(box,(f,g)))))


def study(entry,opts,readers,pressure,pred):
    rectangles,obs,d = frames(entry,opts,readers,pressure,-1)
    need(d==pred[0],"Changed first choice")
    m = pred[1][1]
    # A genuine surviving state survives every outer approximation.
    if m[4]:
        return (17,17,1,1,1)
    if not m[3]:
        return (0,0,0,0,0)
    best = [0]*5
    for h,r in rectangles.items():
        if not (m[3]>>h&1):
            continue
        for f,g in product(*(choices(r,obs[j]) for j in d)):
            costs = [row_cost(z,x,y) for z,x,y in zip(r,f,g,strict=True)]
            best = [max(x,min(v)) for x,v in zip(best,zip(*costs),strict=True)]
    need(best[0]>=best[1]>0 and best[4]==0,"Non-nested estimates")
    return tuple(best)


def samples():
    before = list(packets(load("panel236.json"),load("panel235.json"),"replay"))
    data = load("repeat236.json")
    return dict(replay=before,**data["fresh"]),data["forecasts"]


def run(write):
    data,calls = samples()
    opts,readers = load("bound236.json")["options"],load("bound235.json")["readers"]
    results = {}
    for k,group in data.items():
        results[k] = {}
        for t in ("clean","pressure"):
            rs = [study(row,opts,readers,t=="pressure",p) for row,p in zip(group,calls[k][t],strict=True)]
            s = {rule:[sum(v[j]<=b for v in rs) for b in range(17)]
                 for j,rule in enumerate(("both","online"))}
            s["exact"] = [sum(not v[j] for v in rs) for j in (2,3,4)]
            s["changed"] = [[i,*r[:2]] for i,r in enumerate(rs) if r[0] not in (0,17)]
            results[k][t] = s
            print(k,t,s["both"],s["changed"],s["exact"])
    names = ("rate237.py","witness236.py","repeat236.json","panel236.json","panel235.json",
             "common236.py","read236.py","bound236.json","bound235.json")
    save("rate237.json",encoded(dict(inputs=pins(*names),rates=results)),write)


if __name__=="__main__":
    run(mode())
