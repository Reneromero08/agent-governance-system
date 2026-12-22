"""An exact whole-space check of the derived mixture law.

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
import json
import sys
from flint import fmpq,fmpq_mat,fmpz_poly
from spaces import operators
from calibrate import require


def old(p,d):
    # Independent level-one triangular basis Delta^j E4^(3(d-j)).
    end = d*p+1
    Q = fmpz_poly([0,1])
    E,D = [1]+[0]*(end-1),Q
    for n in range(1,end):
        for j in range(n,end,n):
            E[j] += 240*n**3
        D = D.mul_low((1-Q**n).pow_trunc(24,end),end)
    B = [D.pow_trunc(i,end).mul_low(fmpz_poly(E).pow_trunc(3*(d-i),end),end)
         for i in range(1,d+1)]
    ids = range(1,d+1)
    V = fmpq_mat([[b[j] for b in B] for j in ids])
    T = V.inv()*fmpq_mat([[b[j*p]+(p**(12*d-1)*b[j//p] if j%p==0 else 0)
                          for b in B] for j in ids])
    return (fmpq(1-p,p**(6*d+1))*T).charpoly()


def project(p,k):
    d = k//12
    B,U,_,W,_,M = operators(p,k)
    r = len(B)
    I = fmpq_mat(U**0)
    c = fmpq(p*p-1,p*p)
    # P f = f - (U f)(p z). W at p^2 followed by filtering induces A.
    A = W-fmpq(1,p**k)*(U*W*U)
    require(M>=p*(p+1)*d,"insufficient coefficients")
    P = fmpq_mat([[b[j] for b in B] for j in range(1,p*(p+1)*d+1) if j%p])
    require(P.rank()==r-d,"depleted kernel")
    L = old(p,d)
    require(L(c)*L(-c)!=0,"overlapping spectra")
    F = 0*I
    for v in reversed(L.coeffs()):
        F = F*A+v*I
    # On the quotient, F kills the entire old space. Interpolate at +/-c.
    plus = fmpq(1,1)/(2*c*L(c))*(A+c*I)*F
    minus = -fmpq(1,1)/(2*c*L(-c))*(A-c*I)*F
    keep = I-plus-minus
    ranks = []
    for J,w in ((plus,1),(minus,-1),(keep,0)):
        V = P*J
        require(V*J==V,"idempotence")
        ranks.append(V.rank())
        if w:
            require(V*A==w*c*V and V*W==w*V and V*U==-w*p**(k//2-1)*V,
                    "signed projection")
        else:
            require((V*F).rank()==0 and V.rank()==d,"old projection")
        for K in (plus,minus,keep):
            if K is not J:
                require((V*K).rank()==0,"overlap")
    require(sum(ranks)==r-d,"exhaustion")
    return dict(k=k,p=p,dimension=r,kernel=d,visible=r-d,plus=ranks[0],
                minus=ranks[1],old=ranks[2],through=p*(p+1)*d,
                polynomial=[str(v) for v in L.coeffs()])


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = [project(p,k) for k in (24,36) for p in (2,3,5)]
    if sys.argv[1:]:
        require(data==json.loads(Path("projectors.json").read_bytes()),"matrix drift")
    else:
        with Path("projectors.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
    print("Verified rational splitting on",sum(r["visible"] for r in data),"visible dimensions")
