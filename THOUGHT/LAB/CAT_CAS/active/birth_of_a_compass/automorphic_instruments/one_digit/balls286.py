"""Conditional infinite odd angular enclosures for the twelve inherited windows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh balls286.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared Hecke data across gas, space and complex angles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional arithmetic readout and finite angular transforms
"""
from functools import cache
from itertools import combinations

from flint import arb,acb,ctx

from design282 import pin,check,save
from verify280 import panel,windows,line,ratio,A,norm,xy,load
ANG,TIMES = (4,8),(0,7,31,127)

DEN = 10**15
ctx.prec = 160


def scalar(q):
    return arb(q.numerator)/q.denominator


@cache
def sine(k,z):
    a,b = xy(z)
    return (acb(a,b)**k).imag/(arb(norm(z))**(k//2))


@cache
def factor(k,t,z):
    return sine(k,z)/sine(k,A)*(acb(norm(z))/5)**(-acb(10,t)/2)


@cache
def tail(k):
    # At fixed n the folded octant contains at most sqrt(n) modes.
    # Beyond 1024 compare sum n^-4 to its integral.
    z = arb(1)/(3*1024**3)
    for a in range(2,33):
        for b in range(1,a):
            n = a*a+b*b
            if 125<n<=1024:
                z += 1/(arb(n)**4*arb(n).sqrt())
    return z*5**5/(2*abs(sine(k,A)))


def ball(h,k,t,R):
    center = acb(1)
    spread = arb(0)
    for z,box in h.items():
        if z==A:
            continue
        lo,hi = ratio(box,h[A])
        f = factor(k,t,z)
        center += scalar((lo+hi)/2)*f
        spread += scalar((hi-lo)/2)*abs(f)
    x,y = [int((part.mid()*DEN).floor().unique_fmpz()) for part in (center.real,center.imag)]
    err = abs(center-acb(x,y)/DEN)+spread+R*tail(k)
    radius = int((err.upper()*DEN).ceil().unique_fmpz())+1
    check(err<arb(radius)/DEN,"outward rounding")
    return x,y,radius


def apart(p,q):
    return sum((p[i]-q[i])**2 for i in range(2))>(p[2]+q[2])**2


def run():
    bank = panel()
    known = windows()
    R = [r["ratio"] for k in (270,271) for r in load("field"+str(k))["rows"]]
    check(len(known)==len(R)==12,"twelve windows")
    rows = []
    for i,(seed,_) in enumerate(known):
        check(seed==bank[i][0]["seed"],"window")
        h = line(bank[i][1])[A]
        rows.append([ball(h,k,t,R[i]) for k in ANG for t in TIMES])
    bits = []
    for i,j in combinations(range(12),2):
        hits = [s for s,(p,q) in enumerate(zip(rows[i],rows[j],strict=True)) if apart(p,q)]
        bits.append([i,j,hits])
    counts = [sum(s in hits for i,j,hits in bits) for s in range(8)]
    files = ["balls286.py","reverse286.json","verify280.py","score280.json"]
    files += [f+".json" for f in ("field270","field271","wall270","wall271","simple270","tight271")]
    return dict(inputs={p:pin(p) for p in files},scale=DEN,rows=rows,separations=bits,counts=counts,
                worst=max(p[2] for row in rows for p in row),joint=sum(bool(x) for i,j,x in bits))


if __name__=="__main__":
    d = run()
    print(d["counts"],d["joint"],d["worst"]/DEN)
    save("balls286.json",d)
