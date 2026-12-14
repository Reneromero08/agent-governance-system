"""Intersect support on six possible row associations before returning a sign.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh read236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from fractions import Fraction as Q
from itertools import combinations,permutations
from read235 import UNIT,LOG,SHELL,box,extend,diff,first,matching,reverse
from peel227 import need

P = tuple(permutations(range(3)))
ALL = (1<<len(P))-1


def axes(rows,r,stress):
    xs,ys = [],[]
    for row in rows:
        xs.append(box(*first(row,r,stress)))
        y = SHELL
        for k in (1,2,3):
            y = extend(row,r,stress,k,y)
        ys.append(y)
    return xs,ys


def zlist(rows,d,stress):
    return [round(Q(diff(row,0,stress)*d["q"],2*LOG))*UNIT for row in rows]


def pair(xs,ys,p):
    return [(xs[i],ys[j]) for i,j in enumerate(p)]


def project(x,y,d):
    # Include the new measurement error. All endpoints in 10^-24.
    a,b = sorted(u*d["c"] for u in x)
    return a+(y[0]-d["cap"])*UNIT,b+(y[1]+d["cap"])*UNIT


def permits(bag,z):
    return any(all(bag[i][0]<=z[j]<=bag[i][1] for i,j in enumerate(p)) for p in P)


def separation(a,b):
    # Smallest signed maximum separation after relabelling the three reports.
    g = [[max(u-y,x-v) for x,y in b] for u,v in a]
    return min(max(g[0][i],g[1][j],g[2][k]) for i,j,k in P)


def inspect(xs,ys,d):
    bags = [[project(x,y,d) for x,y in pair(xs,ys,p)] for p in P]
    distances = [separation(a,b) for a,b in combinations(bags,2)]
    return (sum(v>0 for v in distances),min(distances)),bags


def choose(xs,ys,options):
    # Maximize the number of impossible collisions, then the worst signed margin.
    designs = [inspect(xs,ys,d) for d in options]
    order = sorted(range(len(options)),key=lambda i:designs[i][0],reverse=True)
    return order,designs


def signs(a,xs,ys):
    return [int(matching(a,b,1))+2*int(matching(a,b,-1))
            for b in (pair(xs,ys,p) for p in P)]


def reduce_signs(masks,bits):
    ret = 0
    for j,mask in enumerate(masks):
        if bits>>j&1:
            ret |= mask
    return ret


def one(a,masks,design,d,z):
    # Accept every pairing with a feasible assignment to the unordered reports.
    (count,margin),bags = design
    bits = sum(1<<i for i,b in enumerate(bags) if permits(b,z))
    pred = [project(x,y,d) for x,y in a]
    direct = int(permits(pred,z))+2*int(permits(pred,[-u for u in z]))
    return [bits,reduce_signs(masks,bits),direct,count,margin]


def fuse(masks,answers):
    bits,early,direct = ALL,3,3
    for survivors,sign,probe,*_ in answers:
        bits &= survivors
        early &= sign
        direct &= probe
    late = reduce_signs(masks,bits)
    # Only compare signs after requiring the *same* assignment across all probes.
    need((late & early)==late,"Projection expanded")
    return [bits,late,early,direct,late & direct]


def observe(packet,readers,options,stress,mirror):
    a,x,y,bank = packet
    need(len(a)==len(x)==len(y)==3 and len(options)==len(bank),"List size")
    alice = pair(*axes(a,readers[0],stress),P[0])
    # Juxtaposition here serves only to parse the two independent lists.
    xs,ys = axes([u+v for u,v in zip(x,y,strict=True)],readers[1],stress)
    if mirror:
        xs,ys = list(map(reverse,xs)),list(map(reverse,ys))
    masks = signs(alice,xs,ys)
    order,designs = choose(xs,ys,options)
    # The choice is final before any mixed observation is read.
    stage = []
    for i in order:
        z = zlist(bank[i],options[i],stress)
        stage.append(one(alice,masks,designs[i],options[i],[-u for u in z] if mirror else z))
    return dict(xy=masks,order=order,probes=stage,two=fuse(masks,stage[:2]),all=fuse(masks,stage))
