"""The reader uses only projected values on the returned grid.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test a one-class operator identity on genuine Picard waves
OFF-FRAME: supplied automorphy, spectral interval and projected spatial access
"""
from fractions import Fraction as F
from flint import acb,arb

Q = 10**12
CENTER = "64.45547594040859"


def check(t,reason):
    if not t:
        raise ValueError(reason)


def real(v):
    return arb(v.numerator)/v.denominator


def box(x):
    def lower(y):
        return int((y*Q).lower().floor().unique_fmpz())
    return [lower(x),-lower(-x)]


def grid(b,k):
    # The torus killed by multiplication by 3*b^k. Enumerate the
    # subgroup via its two generators to handle noncyclic quotients too.
    a,c = b
    if k==2:
        a,c = a*a-c*c,2*a*c
    n = a*a+c*c
    order = 9*n
    seen = {(0,0)}
    todo = [(0,0)]
    while todo:
        i,j = todo.pop()
        for x,y in ((3*a,-3*c),(3*c,3*a)):
            v = ((i+x)%order,(j+y)%order)
            if v not in seen:
                todo.append(v)
                seen.add(v)
    check(len(seen)==order,"grid")
    return [(F(i,order),F(j,order),F(100,n)) for i,j in sorted(seen)]


def read(b,k,record):
    x,y = b
    q = x*x+y*y
    a,c = (x,y) if k==1 else (x*x-y*y,2*x*y)
    points = grid(b,k)
    total = acb(0)
    for (u,v,h2),(r,s) in zip(points,record,strict=True):
        angle = -2*real(a*u-c*v)
        z = acb(arb(r[0]).union(arb(r[1])),arb(s[0]).union(arb(s[1])))/Q
        total += z*acb(angle).exp_pi_i()
    total /= len(points)
    # All aliases lie in m*(1+3Z[i]); |1+3j|>=2 off center.
    # After scaling by q the coefficient bound there is 1300 |index|.
    pi = arb.pi()
    t = 20*pi*arb(1).sin()
    first = 13000*16*3**2*(66-2*t).exp()*(pi/(4*t)).sqrt()
    ratio = (arb(4)/3)**2*(-t).exp()
    check(ratio<1,"alias")
    alias = first/(1-ratio)
    r = arb(CENTER)
    z = acb(20*pi).bessel_k(acb(0,r))
    check(z.imag.contains(0),"real")
    alpha = arb(1)/10
    v = 20*pi*alpha.sin()
    fee = (66*alpha-v).exp()*(alpha*(pi/(2*v)).sqrt()+1/v)/10**10
    kernel = z.real*(pi*r/2).exp()+arb(0,fee.upper())
    check(abs(kernel)>arb(1)/5,"normalizer")
    height = real(points[0][2]).sqrt()
    recovered = (q if k==2 else 0)-(q*total+acb(arb(0,alias.upper()),arb(0,alias.upper())))/(height*kernel)
    check(recovered.imag.contains(0),"imaginary residual")
    return dict(real=box(recovered.real),imag=box(recovered.imag),size=len(points),
                alias_upper=box(alias)[1],radial=box(height*kernel))
