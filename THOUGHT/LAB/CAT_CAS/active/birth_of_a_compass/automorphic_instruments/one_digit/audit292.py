"""Independently enumerate all compatible strict orders by logarithmic elimination.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit292.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the calibration needed to recover the 36 rank-one orders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: numerical archive with synthetic multiplicative response and routing
"""
from collections import Counter
from itertools import combinations, product, permutations
from fractions import Fraction as Q
from math import gcd
from pathlib import Path
import json

from design282 import check,pin,save
from design292 import rig,SLOTS
from verify290 import decode


def witnesses(seed):
    routes,slots,_ = rig(seed)
    directions = []
    examples = []
    for r in routes[1:]:
        for k in slots:
            i,j = SLOTS[k]
            v = tuple((r[i],r[j]).count(u)-(i,j).count(u) for u in range(3))
            check(sum(v)==0,"common scale")
            directions.append(v)
            # Anonymous ambiguity. Change source by 2^h, gains by 2^-h.
            for h in product(range(-4,5),repeat=3):
                if sum(a*b for a,b in zip(v,h)):
                    continue
                d = (0,1,3)
                e = tuple(a+b for a,b in zip(d,h))
                def order(a):
                    y = [a[u]+a[w] for u,w in SLOTS]
                    return sorted(range(6),key=y.__getitem__) if len(set(y))==6 else None
                if order(e) and order(e)!=order(d):
                    check(e[r[i]]+e[r[j]]-h[i]-h[j]==d[r[i]]+d[r[j]],"extra equality")
                    examples.append(dict(shift=h,before=order(d),after=order(e)))
                    break
    check(len(examples)==30,"each singleton")
    good = [(a,b) for a,b in combinations(range(30),2)
            if directions[a][0]*directions[b][1]!=directions[b][0]*directions[a][1]]
    return dict(complete=len(good),one=sum(a//6==b//6 for a,b in good),witnesses=examples)


def listing():
    orders = {}
    for a,b in product((-1,1),repeat=2):
        for vals in ((1,2,3),(1,2,5)):
            for x,y,z in permutations(vals):
                d = [x,a*y,b*z]
                p = [d[i]*d[j] for i,j in SLOTS]
                orders[''.join(map(str,sorted(range(6),key=p.__getitem__)))] = tuple(
                    1 if v>0 else -1 for v in p)
    check(len(orders)==36,"all regions")
    return orders


def possible(z,seq,s):
    # Eliminate log magnitudes. Store exp(RHS) as a rational and keep strict flags.
    constraints = {}
    def add(row,bound,strict=False):
        if not any(row):
            return bound>1 or (bound==1 and not strict)
        value = (bound,not strict)
        if row not in constraints or value<constraints[row]:
            constraints[row] = value
        return True
    def vec(t):
        return tuple(SLOTS[t].count(j) for j in range(3))
    order = list(map(int,seq))
    if any(z[i][0]>=z[j][1] for i,j in combinations(order,2)):
        return False
    for k,(l,h) in enumerate(z):
        if s[k]<0:
            l,h = -h,-l
        if h<=0:
            return False
        add(vec(k),Q(h))
        if l>0:
            add(tuple(-t for t in vec(k)),Q(1,l))
    for i,j in zip(order,order[1:]):
        if s[i]==s[j]:
            add(tuple(s[i]*(u-v) for u,v in zip(vec(i),vec(j))),Q(1),True)
    for _ in range(3):
        if not constraints:
            return True
        n = len(next(iter(constraints)))
        j = min(range(n),key=lambda k:sum(r[k]>0 for r in constraints)*sum(r[k]<0 for r in constraints))
        prev,constraints = constraints,{}
        up,down = [],[]
        for r,(val,weak) in prev.items():
            t = r[:j]+r[j+1:]
            if r[j]:
                (up if r[j]>0 else down).append((abs(r[j]),t,val,weak))
            elif not add(t,val,not weak):
                return False
        for (a,u,x,wu),(b,v,y,wv) in product(up,down):
            g = gcd(a,b)
            i,k = b//g,a//g
            if not add(tuple(i*m+k*n for m,n in zip(u,v)),x**i*y**k,not (wu and wv)):
                return False
    return True


def run():
    obj = json.loads(Path("orders292.json").read_bytes())
    designs = json.loads(Path("seal292.json").read_bytes())["plans"]
    checks = []
    for plan in designs:
        w = witnesses(plan["seed"])
        counts = plan["design"]["counts"][2]
        check(w["complete"]==counts["one_route"]+counts["multi_route"]
              and w["one"]==counts["one_route"],"independent census")
        checks.append(w)
    data = json.loads(Path("spatial290.json").read_bytes())
    rows = [r["channels"] for r in data["rows"]]
    orders = listing()
    counts = Counter()
    supports = []
    for (a,b),r,t in zip(combinations(range(76),2),*(p["records"] for p in obj["runs"]),strict=True):
        check(r["pair"]==t["pair"]==[a,b],"pair")
        z = decode(rows[a],rows[b],data["scale"])
        opts = sorted(o for o,s in orders.items() if possible(z,o,s))
        check(r["truth"] in opts,"missing truth")
        letter = opts[0] if len(opts)==1 else "?"
        check(letter==r["answers"]["exact_rank"]==t["answers"]["exact_rank"],"independent inference")
        counts[len(opts)] += 1
        supports.append(opts)
    print(counts, "example",supports[0],"maximum",max(map(len,supports)))
    save("audit292.json",dict(source=pin("orders292.json"),calibration=checks,
                              counts={str(k):v for k,v in counts.items()},orders=supports))


if __name__=="__main__":
    run()
