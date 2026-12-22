"""Exact level-two spaces, Fricke sectors and isolated T3 eigenlines.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error gate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rejection by a second cusp on primitive twists
OFF-FRAME: theory with supplied character and old family, held-out primitive sources
"""
from flint import arb,acb,fmpz_poly,fmpz_mat,fmpq,fmpq_mat
from gate import require

M = 1024


def basis(d):
    e = [1]+[0]*M
    for n in range(1,M+1):
        for j in range(n,M+1,n):
            e[j] += 240*n**3
    h = [e[n//2] if n%2==0 else 0 for n in range(M+1)]
    A = fmpz_poly([(u-v)//240 for u,v in zip(e,h)])
    B = fmpz_poly([(16*v-u)//15 for u,v in zip(e,h)])
    require(240*A==fmpz_poly(e)-fmpz_poly(h) and
            15*B==16*fmpz_poly(h)-fmpz_poly(e),"integrality")
    return [A.pow_trunc(j,M+1).mul_low(B.pow_trunc(3*d-j,M+1),M+1)
            for j in range(1,3*d)]


def operators(d,B):
    r = len(B)
    prefix = fmpz_mat([[p[n] for p in B] for n in range(1,r+1)])
    require(prefix.det()==1,"leading coefficients")
    inv = prefix.inv(integer=True)
    U = inv*fmpz_mat([[p[2*n] for p in B] for n in range(1,r+1)])
    T = inv*fmpz_mat([[p[3*n]+(3**(12*d-1)*p[n//3] if n%3==0 else 0)
                       for p in B] for n in range(1,r+1)])
    W = fmpq_mat([[fmpq(64)**(3*d-2*j) if i+j==3*d else 0
                   for j in range(1,r+1)] for i in range(1,r+1)])
    require(U*T==T*U and W*W==fmpq_mat(T**0) and W*T==T*W,"operator relations")
    return U,T,W


def signed_space(U,T,W,u,w):
    # Work with an integer kernel, normalize its independent columns by RREF.
    kernel,count = (U-u*(U**0)).nullspace()
    if not count:
        return None
    K = fmpq_mat([[kernel[i,j] for j in range(count)] for i in range(U.nrows())])
    E,rank = K.transpose().rref()
    require(rank==count and W*K==w*K,"Fricke sign")
    pivots = [next(j for j in range(E.ncols()) if E[i,j]) for i in range(rank)]
    K = E.transpose()
    Z = T*K
    H = fmpq_mat([[Z[i,j] for j in range(rank)] for i in pivots])
    require(K*H==Z and U*K==u*K,"sector restriction")
    return K,H


def modes(K,H):
    n = H.ncols()
    poly = H.charpoly()
    integral = fmpz_poly([int(a.p) for a in poly.coeffs()])
    require(all(a.q==1 for a in poly.coeffs()),"integral T3 polynomial")
    denom = 2**840
    roots = []
    for root,mult in integral.complex_roots():
        a = int((root.real.mid()*denom).floor().unique_fmpz())
        l,r = fmpq(a-1,denom),fmpq(a+2,denom)
        require(mult==1 and integral(l)*integral(r)<0,"T3 bracket")
        roots.append(arb(l).union(arb(r)))
    require(len(roots)==n and all(not x.overlaps(y) for j,x in enumerate(roots)
                                  for y in roots[:j]),"T3 multiplicity")
    rows = []
    A = K
    for _ in range(n):
        rows.append(A.tolist()[0])
        A = A*H
    # The unit coefficient of T3^j acting on a normalized eigenform is lambda^j.
    lift = (K*fmpq_mat(rows).inv()).tolist()
    for x in sorted(roots):
        powers = [x**j for j in range(n)]
        yield x,[sum(u*v for u,v in zip(row,powers)) for row in lift]


def outside(d):
    B = basis(d)
    U,T,W = operators(d,B)
    total = 0
    for w in (-1,1):
        u = -w*2**(6*d-1)
        sector = signed_space(U,T,W,u,w)
        if sector is None:
            continue
        for lam,vector in modes(*sector):
            c = [sum(a*p[n] for a,p in zip(vector,B)) for n in range(M+1)]
            require(c[1].contains(1) and c[2].contains(u) and c[3].overlaps(lam),"normalization")
            require(all(c[2*n].overlaps(u*c[n]) for n in range(1,M//2+1)),"U2 extension")
            require(all((c[3*n]+(3**(12*d-1)*c[n//3] if n%3==0 else 0)).overlaps(lam*c[n])
                        for n in range(1,M//3+1)),"T3 extension")
            total += 1
            yield w,vector,c
    require(total==d-1,"incomplete newspace")


def level_two(vector,z):
    # Cube the generators to obtain ratios of modular discriminants.
    # Eta products choose the branch with positive leading coefficient
    # and keep the exponentially small A visible at either sample height.
    e,h = z.modular_eta(),(2*z).modular_eta()
    a,b = h**16/e**8,e**16/h**8
    return sum(c*a**j*b**(len(vector)+1-j) for j,c in enumerate(vector,1))
