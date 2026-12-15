"""Bound the whole boundary before issuing a polygon winding or a one-root disk.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh contour260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from math import factorial,isqrt
import numpy as np
from flint import ctx,arb,acb,acb_poly,acb_mat,arb_mat
from frame257 import ball
from posterior260 import lift,NS,Z,PRICE,nearest
from peel227 import mode,save,need,digest,encoded,lock
from grade254 import load

SOURCE = ("PLAN260.md","contour260.py","posterior260.py","posterior260.json",
          "thin258.json","joint259.json","stimulus260.json")
A,B,H,K = F(1,2),F(6),F(435,1000),F(12615,1000)
X0,Y0 = (A+B)/2,(H+K)/2
VERTICES = [(A,H),(B,H),(B,K),(A,K)]
Q = 10**6
RADII = (10000,20000,40000,80000,160000,320000)
DEGREE = 140
LIMIT = 16


def point(x,y):
    return acb(ball(x),ball(y))


def high(x):
    return int(x.upper().ceil().unique_fmpz())


def low(x):
    return int(x.lower().floor().unique_fmpz())


def series(rows):
    # One global polynomial per unknown wave. Its domain of validity
    # contains the entire rectangle, with a uniform analytic remainder.
    ctx.threads,ctx.prec = 1,192
    L = arb(342)/100
    need((A-X0)**2+(H-Y0)**2<49 and (arb(max(NS))/5).log()/2<L,"Region")
    tail = ((7-ball(X0)+7)*L).exp()*arb(24)**(DEGREE+1)/factorial(DEGREE+1)
    need(7*L<24 and tail<arb(1)/10**30,"Truncation")
    columns = []
    for m in NS:
        w = (arb(m)/5).log()/2
        a = [(point(7-X0,-Y0)*w).exp()]
        for k in range(1,DEGREE+1):
            a.append(-a[-1]*w/k)
        columns.append(a)
    mat = acb_mat(columns).transpose()
    beta = arb_mat([[arb(q)/Z for q in lift(row["x"])] for row in rows])
    value = (mat*beta.transpose()).transpose().tolist()
    for c in value:
        c[0] += 1
    return [acb_poly(c) for c in value]


def turn(a,b):
    x,y = a
    u,v = b
    cross = x*v-u*y
    if y<=0<v and cross>0:
        return 1
    if v<=0<y and cross<0:
        return -1
    return 0


def distance(a,b):
    # Round the exact minimum Euclidean distance to the chord down.
    x,y = a
    u,v = b
    i,j = u-x,v-y
    d = i*i+j*j
    h = -(x*i+y*j)
    if h<=0:
        return isqrt(x*x+y*y)
    if h>=d:
        return isqrt(u*u+v*v)
    return isqrt((x*v-y*u)**2//d)


def contour(poly,rad):
    cache = {}
    def read(z):
        if z not in cache:
            x,y = z
            a = poly(point(x-X0,y-Y0))
            cache[z] = nearest(a.real*PRICE),nearest(a.imag*PRICE)
        return cache[z]
    cost = dict(vertices=0,panels=0,leaves=0,depth=0)
    def walk(a,b,delta,depth):
        cost["depth"] = max(cost["depth"],depth)
        left,right = read(a),read(b)
        d = distance(left,right)
        # delta is M*h*h/8 in ticks. One tick for endpoint rounding
        # and one for series truncation cover the full segment.
        slack = d-high(delta)-2-rad
        if slack>0:
            cost["leaves"] += 1
            return turn(left,right),slack
        if min(distance(left,left),distance(right,right))+3<=rad:
            raise ArithmeticError("disk_contains_origin")
        if depth>=LIMIT:
            raise ArithmeticError("subdivision_limit")
        mid = ((a[0]+b[0])/2,(a[1]+b[1])/2)
        i,j = walk(a,mid,delta/4,depth+1)
        k,h = walk(mid,b,delta/4,depth+1)
        return i+k,min(j,h)
    pairs = list(zip(VERTICES,VERTICES[1:]+VERTICES[:1]))
    naive = sum(turn(read(a),read(b)) for a,b in pairs)
    total,margin = 0,None
    try:
        for side,(a,b) in enumerate(pairs):
            parts = 6 if side%2==0 else 14
            dx,dy = (b[0]-a[0])/parts,(b[1]-a[1])/parts
            h = ball(abs(dx)+abs(dy))
            for j in range(parts):
                x,y = a[0]+j*dx,a[1]+j*dy
                center = point(x+dx/2-X0,y+dy/2-Y0)
                local = poly(acb_poly([center,1]))
                m = arb(0)
                for v in reversed(local.derivative().derivative().coeffs()):
                    m = m*h/2+abs(v)
                cost["panels"] += 1
                d,p = walk((x,y),(x+dx,y+dy),m*h*h*PRICE/8,0)
                total += d
                margin = p if margin is None else min(margin,p)
        need(total>=0 and margin>0,"Orientation")
        rec = dict(count=total,margin=margin,reason="continuous")
    except ArithmeticError as problem:
        rec = dict(count=None,margin=None,reason=str(problem))
    cost["vertices"] = len(cache)
    return dict(**rec,coarse=naive,**cost)


def proposals(poly):
    # A floating search supplies guesses, never a verdict. Mask trajectories
    # leaving the polynomial disk. Coordinates below are relative to its center.
    c = np.array([complex(float(z.real),float(z.imag)) for z in poly.coeffs()])
    diff = c[1:]*np.arange(1,len(c))
    origin = complex(float(X0),float(Y0))
    z = np.array([complex(x,y)-origin for x in (1,1.5,2.25,3.25,4.5)
                  for y in range(1,13)])
    cost = 0
    for _ in range(24):
        cost += len(z)
        val = np.polynomial.polynomial.polyval(z,c)
        slope = np.polynomial.polynomial.polyval(z,diff)
        good = abs(slope)>1e-10
        z = z[good]-val[good]/slope[good]
        z = z[abs(z)<7]
    hits = {}
    for q in z:
        v = q+origin
        x,y = int(round(v.real*Q)),int(round(v.imag*Q))
        if not (A*Q<x<B*Q and H*Q<y<K*Q):
            continue
        if abs(np.polynomial.polynomial.polyval(q,c))>1e-6:
            continue
        hits[x,y] = abs(np.polynomial.polynomial.polyval(q,diff))
    return sorted(hits,key=lambda p:(-round(hits[p],7),p)),cost


def circle(poly,rad):
    roots,effort = proposals(poly)
    cache = {}
    cost = dict(tried=0,proposals=len(roots),newton_pairs=effort)
    for r in RADII:
        for x,y in roots:
            if min(x-A*Q,B*Q-x,y-H*Q,K*Q-y)<r:
                continue
            cost["tried"] += 1
            if (x,y) not in cache:
                z = point(F(x,Q)-X0,F(y,Q)-Y0)
                cache[x,y] = [abs(v) for v in poly(acb_poly([z,1])).coeffs()]
            vals = cache[x,y]
            a = arb(r)/Q
            rem = arb(0)
            for m in reversed(vals[2:]):
                rem = rem*a+m
            proof = low(PRICE*(a*vals[1]-vals[0]-rem*a*a))-rad-1
            if proof>0:
                # Move the disk right by exactly its radius. Its new
                # boundary passes through the old center.
                veto = high(PRICE*vals[0])+1<rad
                return dict(count=1,center=[x,y],radius=r,margin=proof,
                            shifted_veto=veto,**cost)
    return dict(count=None,reason="no_dominant_linear_term",**cost)


def run():
    sealed = load("posterior260.json")
    need(sealed["price"]==PRICE and sealed["restored"],"Units")
    inputs = sealed["rows"]
    polys = series(inputs)
    out = []
    for j,(poly,record) in enumerate(zip(polys,inputs,strict=True)):
        radius = record["radius"]
        box = contour(poly,radius)
        disk = circle(poly,radius)
        out.append(dict(input=record["input"],radius=radius,rectangle=box,disk=disk))
        if j%16==15:
            print(j+1,flush=True)
    print("Issued",*[sum(t[k]["count"] is not None for t in out)
                      for k in ("rectangle","disk")],flush=True)
    return dict(rows=out,unit=PRICE,grid=Q,degree=DEGREE,box=[str(x) for x in (A,B,H,K)])


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("contour260.json",encoded(dict(inputs=src,**run())),write)
