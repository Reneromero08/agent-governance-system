"""Complete the fixed baseline, then give a second baseline the panel support.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family
"""
import sys
from collections import Counter
import compass as c
import emit
import check as v
from observe import read,save,need,signal
from flint import acb,arb,acb_mat


def score(trio):
    stats=Counter()
    for key,raw in zip(read("keys"),read("gas"),strict=True):
        data=[list(map(signal,raw[c.P.index(p)])) for p in trio]
        # Solve for all six polynomial coefficients and three reciprocals directly.
        rows=[]
        for i,p in enumerate(trio):
            for j in range(3):
                u=c.U[p][j]
                row=[0]*9
                row[j]=data[i][j]
                row[3+2*i]=-u
                row[4+2*i]=-u*u
                rows.append(row)
        mat=acb_mat(rows)
        if not abs(mat.det())>0:
            stats["singular"]+=1
            continue
        x=mat.solve(acb_mat([[1]]*9)).entries()
        if any(not abs(a)>0 for a in x[:3]):
            stats["zero"]+=1
            continue
        rule=c.law([1/z for z in x[:3]])
        if not rule:
            stats["abstain"]+=1
            continue
        k,d,eps=rule
        p=trio[0]
        u=c.U[p][3]
        val=signal(emit.reading(key,p,3))/(1+u*(x[3]+u*x[4]))
        predicted=eps*(c.G(k,3)*val).conjugate()/c.G(k,4)*acb(d)**((c.S[3].conjugate()-c.S[4])/2)
        stats["anchors"]+=1
        box=c.bounds(predicted)
        if [k,d]==v.true_law(key) and v.rect(box).contains(v.full(key,4)) and v.diameter(box)<1e-7:
            stats["correct"]+=1
        else:
            stats["failed"]+=1
    return dict(stats)


if __name__=="__main__":
    result={str(t):score(t) for t in [(2,3,5),(11,13,17)]}
    print(result)
    save("fixed",result,"--check" in sys.argv)
