"""Solve the worst translated disk exactly using two planar intersections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh shape267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from itertools import combinations
from math import isqrt
from peel227 import need

O = F(0),F(0)
N = 10**15


def root_up(q):
    r = isqrt(q.numerator//q.denominator)
    return r+(r*r<q)


def norm2(a,b=O):
    return (a[0]-b[0])**2+(a[1]-b[1])**2


def dot(n,x):
    return n[0]*x[0]+n[1]*x[1]


def solve(a,b,x,y):
    d = a[0]*b[1]-a[1]*b[0]
    if not d:
        return None
    return F(x*b[1]-y*a[1],d),F(y*a[0]-x*b[0],d)


def disk3(a,b,c):
    # Longest side covers the third point iff the triangle is
    # nonacute, including collinearity and repeated points.
    p,q,z = max(((a,b,c),(a,c,b),(b,c,a)),key=lambda t:norm2(*t[:2]))
    center = (p[0]+q[0])/2,(p[1]+q[1])/2
    if norm2(center,z)<=norm2(center,p):
        return norm2(center,p),center,2
    v = (b[0]-a[0],b[1]-a[1])
    u = (c[0]-a[0],c[1]-a[1])
    x = solve(v,u,(norm2(b)-norm2(a))/2,(norm2(c)-norm2(a))/2)
    need(x and norm2(x,a)==norm2(x,b)==norm2(x,c),"Bisectors")
    return norm2(x,a),x,3


def circle(points):
    need(points,"Empty polygon")
    if len(points)<=2:
        points = [*points,points[0],points[0]]
    r,c,n = max(disk3(*t) for t in combinations(points,3))
    need(all(norm2(c,p)<=r for p in points),"Uncovered point")
    return r,c,n


def polygon(bands):
    # Normals are scaled by N. The lower and upper offsets
    # in this routine have also been multiplied by N.
    v = set()
    for (n,l,u),(m,a,b) in combinations(bands,2):
        for i in (l,u):
            for j in (a,b):
                x = solve(n,m,i,j)
                if x and all(lo<=dot(k,x)<=hi for k,lo,hi in bands):
                    v.add(x)
    return sorted(v)


def encode_point(x):
    return [str(z) for z in x]


def extremal(normals,widths):
    # Every edge lives in P. At a vertex of the 4-D feasible set,
    # some edge carries two independent tight normals. Relabel
    # that edge first. Check every residual intersection vertex.
    P = [(n,-N*w,N*w) for n,w in zip(normals,widths,strict=True)]
    v = polygon(P)
    need(len(v)>=4 and all((-x,-y) in v for x,y in v),"Body")
    records = []
    counts = []
    for a in v:
        lens = [(n,lo+max(0,dot(n,a)),hi+min(0,dot(n,a))) for n,lo,hi in P]
        u = polygon(lens)
        need(len(u)>=3,"Intersection")
        counts.append(len(u))
        for b in u:
            r,c,l = disk3(O,a,b)
            records.append((r,a,b,c,l))
    r,a,b,c,l = max(records)
    # Each projected range of the maximizing triangle fits inside
    # one shifted strip. These shifts can be correlated in real data.
    t = []
    for n,lo,hi in P:
        vals = [dot(n,x) for x in [O,a,b]]
        mid = (min(vals)+max(vals))/2
        t.append((n,mid+F(lo,2),mid+F(hi,2)))
        need(all(2*abs(x-mid)<=hi for x in vals),"Shift")
    realized = polygon(t)
    s,q,_ = circle(realized)
    need(s==r and q==c,"Unattained translated price")
    return dict(upper=root_up(r),square=str(r),diameter=root_up(max(norm2(p) for p in v)),
                triple=[encode_point(x) for x in [O,a,b]],contacts=l,
                center=encode_point(c),vertices=[encode_point(x) for x in v],
                translated=[encode_point(x) for x in realized],counts=counts,
                candidates=len(records),acute=sum(k[-1]==3 for k in records))
