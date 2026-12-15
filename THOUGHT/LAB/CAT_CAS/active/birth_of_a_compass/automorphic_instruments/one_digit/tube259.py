"""Propagate the recovered intervals into the complex spectral plane.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh phase259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from flint import arb,ctx
from major259 import design,COORD,BASE,EPS,top
from thin258 import caps,ODD,MAX,norms
from frame257 import ball
from peel227 import need

SIGMAS = (F(1,2),*map(F,range(1,9)))
TIMES = (F(0),*(i*F(j,1000) for j in (435,73125,8908250,10000125) for i in (1,-1)))
B = 27
UNIT = 10**20
TICKS = 10**12


def propagate():
    ctx.prec,ctx.threads = 192,1
    d,v = design()
    x,y = caps()
    cap = {int(5*r):m for r,m in {**x,**y}.items()}
    width = dict(v)
    # Each side stays in the same clipped box. Telescope all products.
    width[2560] = (v[80]*(cap[160]+cap[40]/128)+cap[80]*(v[160]+v[40]/128))
    for m in ODD:
        for k in range(1,9):
            if m<<k<=MAX:
                q = 5<<k
                cap[m<<k] = cap[m]*cap[q]
                width[m<<k] = v[m]*cap[q]+v[q]*cap[m]
    need(sorted(width)==sorted(cap)==norms()[1:],"Whole disk")
    return [(ball(F(m,5)).log()/2,ball(cap[m]),ball(width[m])*ball(BASE/2**B))
            for m in sorted(width)]


def bound(table,sigma):
    m,e = arb(0),arb(0)
    for u,c,w in table:
        r = ((7-ball(sigma))*u).exp()
        m += r*c
        e += r*w
    return m,e


def rounded(x):
    return int((x*UNIT).upper().ceil().unique_fmpz())


def test(table,sigma):
    m,e = bound(table,sigma)
    return (e-ball(EPS),e-(1-m)*ball(EPS).sin(),m-1)


def estimate():
    data = propagate()
    # Enclose the three crossing points. An endpoint is returned separately
    # when the bound already passes at the left edge of the declared range.
    crossings = {}
    den = 10**6
    for i,k in enumerate(("complex","phase","nonzero")):
        l,r = den//2,7*den
        need(test(data,F(7))[i]<0,"Right edge")
        if test(data,F(1,2))[i]<0:
            r = l
        else:
            while r-l>1:
                j = (r+l)//2
                val = test(data,F(j,den))[i]
                need(not val.contains(0),"Interval touches zero")
                if val<0:
                    r = j
                else:
                    l = j
        crossings[k] = [l,r]
    rows = {}
    for s in SIGMAS:
        m,e = bound(data,s)
        b = B
        while e*2**(B-b)>ball(EPS):
            b += 1
        while b>16 and e*2**(B+1-b)<ball(EPS):
            b -= 1
        rows[str(s)] = dict(mass=rounded(m),error=rounded(e),
                             radians=rounded((e/(1-m)).asin()) if m+e<1 else None,
                             sufficient_depth=b)
    return dict(unit=UNIT,sigma_unit=den,depth=B,rows=rows,crossings=crossings)


def release(x,y,radius):
    # Conservative treatment of the two output rounding errors.
    r = F(radius,UNIT)+F(1,TICKS)
    return [r<=EPS,bool(ball(r)<arb(int(x*x+y*y)).sqrt()/TICKS*ball(EPS).sin())]
