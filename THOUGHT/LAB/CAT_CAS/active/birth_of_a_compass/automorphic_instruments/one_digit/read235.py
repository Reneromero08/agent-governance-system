"""Decide orientation by compatibility of partially measured rows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh read235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

from fractions import Fraction as Q
from math import comb

from blind234 import balances,send,receive,sign
from peel227 import need

UNIT,LOG = 10**12,10**14
SHELL = (-4*UNIT,4*UNIT)
SHIFT = 949000000
# Absolute magnitude bin boundaries in millionths. Public on the Picard task only.
CUTS = (1940000,2150000,2450000,2594000,2675000)


def reverse(v):
    return (-v[1],-v[0])


def box(x,c):
    return (max(-4*UNIT,x-c),min(4*UNIT,x+c))


def common(a,b):
    return max(a[0],b[0])<=min(a[1],b[1])


def intersects(a,b,s):
    return all(common(x,y if s==1 else reverse(y)) for x,y in zip(a,b,strict=True))


def matching(a,b,s):
    # Alternating paths, all rows of both lists must be covered.
    need(len(a)==len(b)>0 and s in (-1,1),"Shape")
    adj = [[j for j,y in enumerate(b) if intersects(x,y,s)] for x in a]
    match = [-1]*len(b)
    def augment(i,seen):
        for j in adj[i]:
            if j not in seen:
                seen.add(j)
                if match[j]==-1 or augment(match[j],seen):
                    match[j] = i
                    return True
        return False
    return all(augment(i,set()) for i in range(len(a)))


def verdict(a,b):
    u,v = matching(a,b,1),matching(a,b,-1)
    # 2 is a separate model failure. Never cast it as a label.
    return 0 if u and v else 1 if u else -1 if v else 2


def diff(logs,j,stress):
    u,v = logs[2*j:2*j+2]
    z = u-v
    return z-sign(z)*2*SHIFT if stress else z


def first(logs,reader,stress):
    site = reader["x"]["high"]
    x = round(Q(diff(logs,0,stress)*site["q"],2*LOG))
    return x,site["ceiling"]*10**6


def extend(logs,reader,stress,j,previous):
    path = reader["y"][j-1]
    raw = sum(w*diff(logs,k,stress) for k,w in enumerate(path["weights"],1))
    y = round(Q(raw,2*LOG))
    lo,hi = box(y,path["cap"])
    lo,hi = max(lo,previous[0]),min(hi,previous[1])
    need(lo<=hi,"Inconsistent measurements")
    return (lo,hi)


def public_coin(x,y,t):
    # The random d-subset protocol is scored exactly, no Monte Carlo.
    a,b = balances(x),balances(y)
    k = len(a)
    h = sum(u>2*t or abs(v)>4*t for u,v in zip(a,b,strict=True))
    result = receive(y,t,send(x,t))
    need((result!=0)==(h>0),"Coverage")
    j = max(range(k),key=lambda i:abs(b[i]))
    ask = sign(a[j])*sign(b[j]) if abs(b[j])>2*t else 0
    return dict(k=k,active=h,full=result,reply=ask,
                counts=[(d,comb(k,d)-comb(k-h,d),comb(k,d)) for d in (1,3,7,15) if d<=k])


def picard_bit(x):
    net = [0]*(len(CUTS)+1)
    for u in x:
        net[sum(abs(u)>p*10**6 for p in CUTS)] += sign(u)
    return next((sign(c) for c in net if c),0)


def primary(a,b,t):
    # Alice sends the sign of her first nonzero midpoint. Unsafe under noise.
    def discontinuous(x):
        return next((sign(v) for v in balances(x) if v),0)
    return dict(first=discontinuous(a)*discontinuous(b),coin=public_coin(a,b,t))


def run_path(rows,readers,stress,weak=True):
    # Access the first pair in every row, then ask for only the next
    # two logs of the chosen row in each frame. Stop on first decision.
    boxes,orders = [],[]
    for table,design in zip(rows,readers,strict=True):
        vals = [first(r,design,stress) for r in table]
        ids = sorted(range(len(vals)),key=lambda i:abs(vals[i][0]),reverse=not weak)
        orders.append(ids)
        boxes.append([[box(u,c),SHELL] for u,c in vals])
    v = verdict(*boxes)
    if v:
        return v,0
    # Start with the same absolute rank on each side. No correspondence
    # assumption is made in the matching test, even when ranks cross.
    cost = 0
    for k in range(len(rows[0])):
        for depth in (1,2,3):
            for j in (0,1):
                i = orders[j][k]
                boxes[j][i][1] = extend(rows[j][i],readers[j],stress,depth,boxes[j][i][1])
                cost += 1
            v = verdict(*boxes)
            if v:
                return v,cost
    return 0,cost


def isolated(rows,readers,stress,x,y,t):
    # One bit per fixed depth. Alice always sends, ties go to +.
    u,v = [sorted(range(len(q)),key=lambda i:abs(q[i])) for q in (x,y)]
    gate = abs(y[v[1]])-abs(y[v[0]])>2*t
    ans = []
    for d in (1,2,3):
        z = []
        radius = 0
        for r,data,i in zip(readers,rows,(u[0],v[0]),strict=True):
            h = r["y"][d-1]
            z.append(round(Q(sum(w*diff(data[i],k,stress) for k,w
                                 in enumerate(h["weights"],1)),2*LOG)))
            radius += h["cap"]
        ans.append((1 if z[0]>=0 else -1)*sign(z[1]) if gate and abs(z[1])>radius else 0)
    return ans


def compare(rows,readers,stress):
    pairs = [[first(r,design,stress) for r in group] for design,group in zip(readers,rows,strict=True)]
    x,y = [[u for u,c in g] for g in pairs]
    t = sum(g[0][1] for g in pairs)
    out = primary(x,y,t)
    out["bit"] = isolated(rows,readers,stress,x,y,t)
    out["weak"] = run_path(rows,readers,stress,True)
    out["loud"] = run_path(rows,readers,stress,False)
    full = []
    for table,r,base in zip(rows,readers,pairs,strict=True):
        h = []
        for row,(u,c) in zip(table,base,strict=True):
            interval = SHELL
            for d in (1,2,3):
                interval = extend(row,r,stress,d,interval)
            h.append((box(u,c),interval))
        full.append(h)
    out["axes"] = [verdict(*[[[q[j]] for q in table] for table in full]) for j in (0,1)]
    out["joint"] = verdict(*full)
    return out
