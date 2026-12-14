"""Enforce one continuous row value across every observed column.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh common236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from itertools import product
from read235 import reverse
from read236 import P,UNIT,pair,axes,zlist,choose


def feasible(x,y,bands):
    # X is in trillionths, Y in 10^-24. The latent coordinates are REAL.
    # Each band is lo <= c*X + Y <= hi. Include the y box as slope zero.
    # Cross multiply with positive denominators, retaining closed endpoints.
    lo,p,hi,q = x[0],1,x[1],1
    lines = [(0,UNIT*y[0],UNIT*y[1]),*bands]
    for c,l,_ in lines:
        for d,_,h in lines:
            # l - c*X <= h - d*X
            if c==d and l>h:
                return False
            if d>c and (h-l)*q<hi*(d-c):
                hi,q = h-l,d-c
            if c>d and (l-h)*p>lo*(c-d):
                lo,p = l-h,c-d
    return lo*q<=hi*p


def overlap(a,b):
    return max(a[0],b[0]),min(a[1],b[1])


def fits(rect,columns):
    return any(all(feasible(x,y,[col[j] for col,j in zip(columns,ids,strict=True)])
                   for (x,y),ids in zip(rect,zip(*positions,strict=True),strict=True))
               for positions in product(P,repeat=len(columns)))


def support(a,xs,ys,columns):
    # A bit names a complete discrete hypothesis, including the match to Alice.
    # Always use both measurements in the audit, even when one suffices.
    base = first = second = together = 0
    for i,p in enumerate(P):
        for j,align in enumerate(P):
            rect = [(overlap(xs[k],a[r][0]),overlap(ys[p[k]],a[r][1]))
                    for k,r in enumerate(align)]
            if any(l>h for row in rect for l,h in row):
                continue
            marker = 1<<(6*i+j)
            base |= marker
            if fits(rect,columns[:1]):
                first |= marker
            if fits(rect,columns[1:]):
                second |= marker
            if marker & first & second and fits(rect,columns):
                together |= marker
    return [base,first,second,first & second,together]


def prepare(packet,readers,options,pressure):
    a,x,y,bank = packet
    alice = pair(*axes(a,readers[0],pressure),P[0])
    xs,ys = axes([u+v for u,v in zip(x,y,strict=True)],readers[1],pressure)
    i = choose(xs,ys,options)[0][0]
    j = max((j for j,d in enumerate(options) if d["c"]*options[i]["c"]<0),
            key=lambda j:abs(options[j]["c"]))
    return alice,xs,ys,(i,j)


def scan(packet,readers,options,pressure,mirror=False):
    a,xs,ys,indices = prepare(packet,readers,options,pressure)
    if mirror:
        xs,ys = list(map(reverse,xs)),list(map(reverse,ys))
    support_by_sign = []
    for sign in (1,-1):
        columns = []
        for k in indices:
            d = options[k]
            r = d["cap"]*UNIT
            z = zlist(packet[3][k],d,pressure)
            columns.append([(d["c"],v-r,v+r) for u in z for v in [(-1 if mirror else 1)*sign*u]])
        x,y = (xs,ys) if sign==1 else (list(map(reverse,xs)),list(map(reverse,ys)))
        support_by_sign.append(support(a,x,y,columns))
    return list(indices),support_by_sign
