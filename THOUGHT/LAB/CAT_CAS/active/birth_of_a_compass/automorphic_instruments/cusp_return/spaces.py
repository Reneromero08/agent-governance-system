"""Build every challenge source from independent prime-level cusp bases.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error learn.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a deleted local trace from calibrated wave returns
OFF-FRAME: theory with supplied Hecke recurrence, dilation and inversion grammar
"""
from pathlib import Path
import sys
from flint import fmpz_mat,fmpq_mat,fmpq,fmpz_poly
from calibrate import require

parent = Path(__file__).resolve().parents[1]
sys.path.extend(str(parent/d) for d in ("cusp_rejection","blind_projection"))
from spectrum import signed_space,modes
from waves import forms,cusp


def operators(p,k):
    a = 24//(p*p-1)
    n = k*(p+1)//12
    M = p*n+12
    sigma = [0]*(M+1)
    for j in range(1,M+1):
        for i in range(j,M+1,j):
            sigma[i] += j

    def series(r,s,shift):
        # Coefficients from the logarithmic derivative of the eta quotient.
        h = [r*sigma[j]+(p*s*sigma[j//p] if j%p==0 else 0) for j in range(M+1)]
        c = [1]
        for j in range(1,M+1-shift):
            num = -sum(h[i]*c[j-i] for i in range(1,j+1))
            require(num%j==0,"integrality")
            c.append(num//j)
        return fmpz_poly([0]*shift+c)

    A,B = series(-a,p*a,1),series(p*a,-a,0)
    basis = [A.pow_trunc(j,M+1).mul_low(B.pow_trunc(n-j,M+1),M+1)
             for j in range(1,n)]
    ids = range(1,n)
    ell = 3 if p==2 else 2
    leading = fmpz_mat([[v[i] for v in basis] for i in ids])
    require(leading.det()==1,"leading terms")
    inv = leading.inv(integer=True)
    U = inv*fmpz_mat([[v[i*p] for v in basis] for i in ids])
    T = inv*fmpz_mat([[v[i*ell]+(ell**(k-1)*v[i//ell] if i%ell==0 else 0)
                       for v in basis] for i in ids])
    W = fmpq_mat([[fmpq(p)**(a*(p+1)*(n-2*j)//4) if i+j==n else 0
                   for j in ids] for i in ids])
    require(W*W==fmpq_mat(T**0) and T*W==W*T and U*T==T*U,"relations")
    return basis,U,T,W,ell,M


def prime_forms(p,k):
    B,U,T,W,ell,M = operators(p,k)
    count = 0
    for w in (-1,1):
        u = -w*p**(k//2-1)
        sector = signed_space(U,T,W,u,w)
        if sector is None:
            continue
        for lam,v in modes(*sector):
            c = [sum(t*b[j] for t,b in zip(v,B,strict=True)) for j in range(M+1)]
            require(c[1].contains(1) and c[p].contains(u) and c[ell].overlaps(lam),"line")
            require(all(c[j*p].overlaps(u*c[j]) for j in range(1,M//p+1)),"U extension")
            require(all((c[j*ell]+(ell**(k-1)*c[j//ell] if j%ell==0 else 0)).overlaps(lam*c[j])
                        for j in range(1,M//ell+1)),"T extension")
            yield w,v,c
            count += 1
    require(count==k*(p-1)//12-1,"newspace dimension")


def wave(v,p,z):
    if p==1:
        return cusp(v,1,z)
    a = 24//(p*p-1)
    e,h = z.modular_eta(),(p*z).modular_eta()
    A,B = h**(p*a)/e**a,e**(p*a)/h**a
    return sum(t*A**j*B**(len(v)+1-j) for j,t in enumerate(v,1))
