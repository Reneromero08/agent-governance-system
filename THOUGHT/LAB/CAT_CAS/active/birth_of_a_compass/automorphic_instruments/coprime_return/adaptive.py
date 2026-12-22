"""Post-test certificate for simultaneous separation by one adaptive prime.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from source import series,basis
from design import *
from math import lcm
from flint import fmpz_mat as Z, nmod_poly as N, nmod_mat as NM, fmpz
# A quotient of two Frobenius roots in the same weight has degree <=196.
limit=2*196**2
phi=list(range(limit+1))
for p in range(2,limit+1):
    if phi[p]==p:
        for n in range(p,limit+1,p):
            phi[n]-=phi[n]//p
orders=[n for n in range(1,limit+1) if phi[n]<=196]
H=lcm(*orders)
mod=2**61-1
need(fmpz(mod).is_prime(),"prime")
X=N([0,1],mod)
abc=series(17)
checks=[]
for k in range(12,95,2):
    if k==14:
        continue
    g=basis(k,abc,17)
    d=len(g)
    need(Z([[f[p] for f in g] for p in primes[:7]]).rank()==d,"initial rank")
    base=Z([[f[i] for f in g] for i in range(1,d+1)])
    shifted=Z([[f[2*i]+(2**(k-1)*f[i//2] if i%2==0 else 0) for f in g] for i in range(1,d+1)])
    cp=(base.inv(integer=True)*shifted).charpoly()
    # X^d cp(X+2^(k-1)/X). Its roots are the local Frobenius eigenvalues.
    F=sum((int(cp[i])%mod)*X**(d-i)*(X**2+(2**(k-1)%mod))**i for i in range(d+1))
    need(F.degree()==2*d and F.gcd(F.derivative()).degree()==0,"inseparable")
    y=X.pow_mod(H,F)
    v=N([1],mod)
    rows=[]
    for i in range(2*d):
        rows.append([int(v[j]) for j in range(2*d)])
        v=v*y%F
    det=int(NM(rows,mod).det())
    need(det!=0,("power collision",k))
    checks.append([k,d,det])
out=dict(certificate=checks,H=H,modulus=mod,first=primes[:7],orders=len(orders))
save("adaptive",out)
print(len(checks),"simple spectra after power",H)
