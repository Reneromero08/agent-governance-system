"""Independent integer shell counts at every certificate index.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from base import *
from flint import fmpz_mat


def verify(key,bank,r):
    d,F,primes=key
    tests=r["multiplicativity"]
    ceiling=max(q["max_product"] for q in tests)
    required={m for q in tests for n in q["pivots"] for m in [n,q["p"]*n]}
    rows=[]
    for a,b,c in F:
        R0=isqrt(2*ceiling//a)
        R1=isqrt(4*a*ceiling//d)
        counts=Counter()
        for x in range(R0+1):
            for y in range(-R1 if x else 1,R1+1):
                n=a*x*x+b*x*y+c*y*y
                if n in required:
                    counts[n]+=1
        rows.append(counts)
    eq=inside=0
    for t in tests:
        p=t["p"]
        A=bank[primes.index(p)]
        mat=fmpz_mat([[c[n] for c in rows] for n in t["pivots"]])
        need(mat.nrows()==len(F) and int(mat.det())%1009==t["det"]!=0,"minor")
        for n in t["pivots"]:
            need(gcd(n,p)==1,"coprimality")
            for i,row in enumerate(A):
                need(rows[i][p*n]==sum(rows[j][n] for j in row),"coprime law")
            if n>1:
                eq+=1
                inside+=p*n<=N
    return dict(d=d,largest=ceiling,equalities=eq,inside=inside,coordinates=len(F)*eq)


if __name__=="__main__":
    out=[verify(*r) for r in zip(load("secret"),load("blind"),load("rigidity"),strict=True)]
    print(sum(r["equalities"] for r in out),sum(r["inside"] for r in out),
          sum(r["coordinates"] for r in out),max(r["largest"] for r in out))
    save("product_checks",out)
