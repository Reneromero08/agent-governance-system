"""Bound all complex predictions with one raw disturbance across all 620 fitted coefficients.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from flint import arb,ctx
from grade254 import load
from frame257 import ball
from major259 import BASE,design,EPS
from thin258 import COORD,ODD,MAX,caps,H
from peel227 import save,mode,need,encoded,lock,digest

SOURCE = ("joint259.py","JOINTPLAN259.md","thin258.py","thin258.json",
          "audit258.json","major259.py","tube259.py","frame257.py")
UNIT = 10**18
DEPTH = 27


def charge(sigma):
    # Pull all positive costs back through the product lift. Coefficients
    # need not be independent. The 620 inputs have error magnitudes e_m.
    odd,two = caps()
    def r(n):
        return (arb(n)/5)**ball((7-sigma)/2)
    a = {m:r(m) for m in COORD}
    for m in ODD:
        for k in range(1,9):
            if (m<<k)<=MAX:
                u = r(m<<k)
                a[m] += u*ball(two[1<<k])
                a[5<<k] += u*ball(odd[F(m,5)])
    a[80] += r(2560)*ball(two[32]+two[8]/128)
    a[160] += r(2560)*ball(two[16])
    a[40] += r(2560)*ball(two[16]/128)
    return [a[m] for m in COORD]


def geometry(d):
    n = d["sites"]
    data = []
    for m,a in zip(COORD,d["L"],strict=True):
        b = 2*n-a
        om = (arb(m)/5).log()*ball(H)/2
        dc = abs((a*om/2).sin()*(b*om/2).sin()/(a*b*(om/2).sin()**2))
        data.append((om,arb(1)/max(a,b),arb(1)/(a*b),dc))
    rows = []
    for i,(x,c,s,_) in enumerate(data):
        row = []
        for j in range(i+1):
            y,h,t,_ = data[j]
            # Sum of absolute second differences of the product / 4.
            v = s*h+c*t+min(s*h,c*t)
            bound = min(c,h)
            def term(angle):
                if angle.contains(0):
                    return bound
                return min(bound,v/(angle/2).sin()**2)
            row.append((term(x-y)+term(x+y))/2)
        rows.append(row)
    return rows,[z[3] for z in data]


def high(x):
    return int((x*UNIT).upper().ceil().unique_fmpz())


def price(sigma,d,v,rows,dc):
    n = d["sites"]
    a = charge(sigma)
    prior = sum(u*ball(v[m]) for m,u in zip(COORD,a,strict=True))
    noise = sum(u*k/10**6 for u,k in zip(a,d["noise"],strict=True))
    mean = 2*sum(u*k for u,k in zip(a,dc,strict=True))
    q = arb(0)
    for i,(x,w) in enumerate(zip(a,rows,strict=True)):
        q += x*(x*w[i]+2*sum(a[j]*w[j] for j in range(i)))
    projection = 2*((2*n-1)*q).sqrt()
    e = ball(BASE/2**DEPTH)
    ans = e*(prior-noise+mean+projection)
    return dict(marginal=high(e*prior),dynamics=high(e*(prior-noise)),dc=high(e*mean),
                projection=high(e*projection),joint=high(ans))


def run():
    ctx.prec,ctx.threads = 192,1
    d,v = design()
    need(F(d["rate"])**44<=BASE/2**DEPTH/100000 and
         all(v[m]>F(k,10**6) for m,k in zip(COORD,d["noise"],strict=True)),
         "Stopping margin")
    need(len(load("audit258.json")["rows"])==620,"Inherited frame")
    ctx.prec = 128
    g,dc = geometry(d)
    rows = {}
    for s in (F(1,2),F(1),F(7)):
        rows[str(s)] = row = price(s,d,v,g,dc)
        print(s,{k:r/UNIT for k,r in row.items()},flush=True)
    verdict = rows["1/2"]["joint"]<=EPS*UNIT
    return dict(unit=UNIT,depth=DEPTH,rows=rows,cells=sum(map(len,g)),passed=verdict)


if __name__=="__main__":
    write = mode()
    inputs = {f:digest(lock(f)) for f in SOURCE}
    save("joint259.json",encoded(dict(inputs=inputs,**run())),write)
