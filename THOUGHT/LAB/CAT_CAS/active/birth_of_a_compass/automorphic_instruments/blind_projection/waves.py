"""Independent spectral construction from T3 and the eta product.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
from flint import acb,arb,fmpq,fmpz_mat,fmpz_poly

M = 1024


def check(condition,reason):
    if not condition:
        raise ValueError(reason)


def forms(d):
    # Euler pentagonal expansion for the eta product.
    pent = [1]+[0]*M
    for j in range(1,M+1):
        if j*(3*j-1)//2>M:
            break
        for i in (-j,j):
            n = i*(3*i-1)//2
            if n<=M:
                pent[n] = 1 if j%2==0 else -1
    D = fmpz_poly([0,1])*fmpz_poly(pent).pow_trunc(24,M)
    g = [1]+[0]*M
    for n in range(1,M+1):
        for j in range(n,M+1,n):
            g[j] -= 504*n**5
    E = fmpz_poly(g)
    B = [D.pow_trunc(i,M+1).mul_low(E.pow_trunc(2*(d-i),M+1),M+1)
         for i in range(1,d+1)]
    A = fmpz_mat([[p[n] for p in B] for n in range(1,d+1)])
    V = fmpz_mat([[p[3*n]+(3**(12*d-1)*p[n//3] if n%3==0 else 0)
                   for p in B] for n in range(1,d+1)])
    T = A.inv(integer=True)*V
    poly = T.charpoly()
    roots = []
    denom = 2**460
    for r,m in poly.complex_roots():
        a = int((r.real.mid()*denom).floor().unique_fmpz())
        l,h = fmpq(a-1,denom),fmpq(a+2,denom)
        check(m==1 and poly(l)*poly(h)<0,"T3 bracket")
        roots.append(arb(l).union(arb(h)))
    check(len(roots)==d and all(not a.overlaps(b) for j,a in enumerate(roots)
                                for b in roots[:j]),"simple complete T3")
    # Apply the unnormalized spectral projector to the last basis vector.
    for j,lam in enumerate(roots):
        v = [arb(0)]*(d-1)+[arb(1)]
        for i,x in enumerate(roots):
            if i!=j:
                v = [sum(a*b for a,b in zip(row,v))-x*t for row,t in zip(T.tolist(),v)]
        check(abs(v[0])>0,"empty projection")
        w = [z/v[0] for z in v]
        coeff = [sum(z*p[n] for z,p in zip(w,B)) for n in range(M+1)]
        check(coeff[1].contains(1) and coeff[3].overlaps(lam),"T3 normalization")
        yield w,coeff


def cusp(w,N,z):
    def base(t):
        D = t.modular_delta()
        G = 27*t.elliptic_invariants()[1]/(8*arb.pi()**6)
        return sum(a*D**j*G**(2*(len(w)-j)) for j,a in enumerate(w,1))
    if N==1:
        return base(z)
    return (base(z+arb(1)/4)-base(z+arb(3)/4))/acb(0,2)


def twist(N,n):
    return 1 if N==1 else 0 if n%2==0 else (-1)**(n//2)


def weights(d):
    s = acb(arb(12*d-1)/2+4,arb.pi()/((arb(9)/4).log()))
    return [acb(n)**(-s) for n in range(1,M+1)]


def gas(values,N,terms):
    a = sum(twist(N,n)*values[n]*a for n,a in enumerate(terms,1))
    # l2 radius on the entire omitted complex sum, charged just once.
    return a,arb(1)/(M*M)
