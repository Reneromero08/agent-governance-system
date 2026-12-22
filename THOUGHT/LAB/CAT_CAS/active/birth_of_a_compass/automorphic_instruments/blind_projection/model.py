"""Derive the complete candidate family without wave observations.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
from flint import arb,acb,fmpz_mat,fmpz_poly

Q = 10**15
CUT = 127
PRIMES = [p for p in range(2,CUT+1) if all(p%q for q in range(2,p))]


def need(test,msg):
    if not test:
        raise ValueError(msg)


def basis(d):
    n = CUT+1
    E,F = [1]+[0]*CUT,[1]+[0]*CUT
    for a in range(1,n):
        for j in range(a,n,a):
            E[j] += 240*a**3
            F[j] -= 504*a**5
    A = fmpz_poly(E).pow_trunc(3,n)
    diff = A-fmpz_poly(F).pow_trunc(2,n)
    D = fmpz_poly([int(x)//1728 for x in diff.coeffs()])
    need(1728*D==diff,"Delta")
    return [D.pow_trunc(j,n).mul_low(A.pow_trunc(d-j,n),n) for j in range(1,d+1)]


def roots(poly,d):
    # Floating balls merely propose rational brackets. Exact sign changes
    # for d disjoint intervals exhaust the monic degree-d polynomial.
    scale = 2**180
    coeff = list(map(int,poly.coeffs()))
    def sign(n):
        v = 0
        for j,a in enumerate(reversed(coeff)):
            v = v*n+a*scale**j
        return v
    pts = sorted(int((r.real.mid()*scale).floor().unique_fmpz())
                 for r,m in poly.complex_roots())
    need(len(pts)==d and len(coeff)==d+1 and coeff[-1]==1,"degree")
    need(all(b-a>4 for a,b in zip(pts,pts[1:])),"overlapping roots")
    need(all(sign(x-2)*sign(x+2)<0 for x in pts),"root brackets")
    return [arb(x,2)/scale for x in pts],pts


def candidates(d):
    base = basis(d)
    def row(n):
        return [int(p[n]) for p in base]
    prefix = fmpz_mat([row(n) for n in range(1,d+1)])
    image = fmpz_mat([[int(p[2*n])+(2**(12*d-1)*int(p[n//2]) if n%2==0 else 0)
                       for p in base] for n in range(1,d+1)])
    T = prefix.inv(integer=True)*image
    r = fmpz_mat([row(1)])
    obs = []
    for _ in range(d):
        obs.append(r.tolist()[0])
        r = r*T
    inv = fmpz_mat(obs).inv()
    lam,pts = roots(T.charpoly(),d)
    output = []
    for x in lam:
        powers = [x**j for j in range(d)]
        weights = [sum(v*a for v,a in zip(powers,line)) for line in inv.tolist()]
        def coeff(n):
            return sum(v*a for v,a in zip(weights,row(n)))
        need(coeff(1).contains(1) and coeff(2).overlaps(x),"eigenbasis")
        output.append({p:coeff(p) for p in PRIMES})
    return pts,output


def disk(d,N,values):
    t = arb.pi()/(2*(arb(3)/2).log())
    s = acb(6*d+arb(7)/2,t)
    z = acb(1)
    for p,a in values.items():
        chi = 1 if N==1 else (0,1,0,-1)[p%4]
        w = chi*(acb(p)**(-s))
        z /= 1-a*w+p**(12*d-1)*w*w
    # After normalizing, both local roots have size <= sqrt(p).
    m = arb(CUT)
    logtail = 2*(m**(-arb(5)/2))/(arb(5)/2)/(1-m**(-arb(7)/2))
    center = [int((v*Q).mid().floor().unique_fmpz()) for v in (z.real,z.imag)]
    error = abs(z-acb(*center)/Q)+abs(z)*(logtail.exp()-1)
    return center,int((error*Q).upper().ceil().unique_fmpz())
