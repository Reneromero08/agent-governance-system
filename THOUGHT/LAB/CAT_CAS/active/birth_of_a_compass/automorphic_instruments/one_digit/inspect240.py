"""Independently test pair swaps, full assignments, and calibration from source rows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh inspect240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from collections import Counter
from itertools import combinations,product
from flint import ctx

from bound235 import load,pins
from common236 import feasible,overlap
from forecast240 import READERS,OPTIONS,ARMS,T,references,containing
from gas240 import MENU
from match240 import sets
from binding239 import xmap,parity
from certificate239 import FOUR
from pairs239 import raw
from read236 import axes,zlist,P,reverse
from review238 import band
from peel227 import save,encoded,mode,need

SRC = ("inspect240.py","forecast240.json","companion240.json","gas240.json","match240.json",
       "bound235.json","bound236.json","low_wave239.json","high_wave239.json",
       "common236.py","read236.py","read235.py","review238.py","binding239.py",
       "pairs239.py","certificate239.py","forecast240.py","match240.py","gas240.py")


def columns(rows,menu,stress):
    ax,ay = axes([r[:8] for r in rows],READERS[0],stress)
    x,y = axes([r[8:16] for r in rows],READERS[1],stress)
    strips = []
    for j in menu:
        k = 16+2*MENU.index(j)
        d = OPTIONS[j]
        strips.append([band(d,z//T) for z in zlist([r[k:k+2] for r in rows],d,stress)])
    return ax,ay,x,y,list(zip(*strips,strict=True))


def validate(data,refs):
    ax,ay,x,y,z = data
    least = [10**25,10**30]
    for i,(xi,yi) in enumerate(refs):
        for t,box in ((xi,ax[i]),(yi,ay[i]),(xi,x[i]),(yi,y[i])):
            least[0] = min(least[0],t[0]-box[0],box[1]-t[1])
        for a,b in product(xi,yi):
            for c,l,h in z[i]:
                t = c*a+b*T
                least[1] = min(least[1],t-l,h-t)
    need(min(least)>=0,"Failed reference")
    return least


def relations(data):
    ax,ay,x,y,z = data
    orient = [(ax,ay),(list(map(reverse,ax)),list(map(reverse,ay)))]
    n = len(x)
    ids = range(n)
    joint,bob = {},{}
    for i,j in product(ids,repeat=2):
        bob[i,j] = feasible(x[i],y[j],z[j])
        if bob[i,j]:
            joint[i,j] = [set(k for k in ids if feasible(overlap(x[i],a[k]),
                            overlap(y[j],b[k]),z[j])) for a,b in orient]
        else:
            joint[i,j] = [set(),set()]
    need(all(i in joint[i,i][0] for i in ids),"Identity")
    local = set()
    for i,j in combinations(ids,2):
        if any(a in joint[i,j][0] and b in joint[j,i][0] for a,b in ((i,j),(j,i))):
            local.add((i,j))
    return bob,joint,local


def check_edges(records):
    # Analyze all pairs with the same first y message, including those
    # not selected by the actual observation source.
    edges = Counter()
    for row in records.values():
        groups = {}
        for i,words in row["links"]:
            for z in words:
                groups.setdefault(z[0],set()).add(i)
        clashes = set()
        for u,targets in groups.items():
            for i,j in combinations(sorted(targets),2):
                a,b = xmap(i,u),xmap(j,u)
                fixed = sum(r==s for r,s in zip(P[i],P[j],strict=True))
                need(fixed in (0,1) and (fixed==0)==(parity(a)==parity(b)),"Parity")
                anchor = P[a][0]==P[b][0]
                need(anchor==(P[i][0]==P[j][0]) and not (fixed==0 and anchor),"Anchor")
                if not fixed:
                    edges["cycle"] += 1
                    clashes.add("split")
                else:
                    edges["swap"] += 1
                    if anchor:
                        edges["anchor_fixed"] += 1
                        clashes.add("anchor")
                if FOUR[a]==FOUR[b]:
                    clashes.add("four")
        need(clashes==set(row["failures"])&{"anchor","split","four"},"Pair audit")
    return dict(edges)


def check(group,rows,s,forecast):
    data = columns(rows,ARMS[s["arm"]],s["stress"])
    bob,joint,local = relations(data)
    answers = s["ambiguous"]
    bob_loss,actual,pair,missing = [],[],[],[]
    for idx,t in enumerate(sets(group)):
        hit = any(p in local for p in combinations(t,2))
        if hit:
            pair.append(idx)
        simple = any(bob[i,j] and bob[j,i] for i,j in combinations(t,2))
        if simple:
            bob_loss.append(idx)
        allowed = [p for p in P[1:] if all(bob[i,t[j]] for i,j in zip(t,p,strict=True))]
        need(bool(allowed)==simple,"Bob interval criterion")
        witnesses = []
        for p in allowed:
            for rev in (0,1):
                for q in P:
                    if all(t[k] in joint[i,t[j]][rev] for i,j,k in zip(t,p,q,strict=True)):
                        witnesses.append([P.index(p),P.index(q),rev])
        r = answers.get(str(idx),{})
        need(bool(witnesses)==("y" in r.get("misses",[])),"Independent source decoding")
        need(not hit or witnesses,"Bad pair alarm")
        if witnesses:
            actual.append(idx)
            if not hit:
                missing.append(dict(i=idx,triple=t,witnesses=witnesses))
    if group=="new":
        flags = set(containing(forecast["pairs"]))
        need(set(bob_loss)<=flags,"A safe link was lost")
    return dict(local=sorted(local),bob_loss=len(bob_loss),pair_loss=len(pair),
                actual_loss=len(actual),misses=missing,events=check_edges(answers))


def run(write):
    ctx.threads,ctx.prec = 1,192
    forecasts = load("forecast240.json")["arms"]
    pool = load("gas240.json")["lifts"]
    refs = references(load("companion240.json")["rows"])
    slack = [validate(columns(pool,MENU,s),refs) for s in (False,True)]
    print("Minimum slack",slack,flush=True)
    info = {}
    for key,d in load("match240.json")["records"].items():
        g = d["group"]
        ans = check(g,pool if g=="new" else raw()+pool,d,forecasts[d["arm"]])
        info[key] = ans
        print(key,ans["bob_loss"],ans["pair_loss"],ans["actual_loss"],
              len(ans["misses"]),ans["events"],flush=True)
    save("inspect240.json",encoded(dict(inputs=pins(*SRC),slack=slack,info=info)),write)


if __name__=="__main__":
    run(mode())
