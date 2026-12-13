"""Certify how many message counts attain the equal spacing bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B alphabet196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as F

from band196 import check, finish, options, pins, require, P
from box194 import inverse
from mixed196 import stack, locate, exact
from joint_uncertainty194 import rat,dot
from questions196 import SOURCE,problem,interval


def solve_mean(X,B,y,center,delta,jitter,active,side):
    # Maximize side*mu[2] over both copies. Reconstruct their primal witnesses.
    V = [[a,b,side*c,d] for a,b,c,d in X]
    init = list(map(rat,center))
    init[2] *= side
    scaled = [[r[j]*(1-abs(jitter[j])) for j in active] for r in B]
    A = (V,scaled,y)
    sol,dual,free,pivots,signs = exact(*A,*locate(*A,init))
    sol[2] *= side
    m = len(sol)
    inv = inverse([x+[b[k] for k in free] for x,b in zip(V,scaled,strict=True)])
    cost = [dot(dual,r) for r in zip(*scaled,strict=True)]
    z = [(-1 if c>0 else 1 if c<0 else 0 if k in free else signs[k]) for k,c in enumerate(cost)]
    residual = [v-dot(b,z) for v,b in zip(y,scaled,strict=True)]
    for k,r in zip(free,inv[m:],strict=True):
        z[k] = dot(r,residual)
    mean = [F(0)]*len(jitter)
    for j,t in zip(active,z,strict=True):
        mean[j] = t*(1-abs(jitter[j]))
    for s in (-1,1):
        a = [v+s*d for v,d in zip(sol,delta,strict=True)]
        b = [v+s*d for v,d in zip(mean,jitter,strict=True)]
        require(max(map(abs,b))<=1 and b[:len(P)]==mean[:len(P)],"Bounds on lifted pair")
        require(all(dot(x,a)+dot(row,b)==t for x,row,t in zip(X,B,y,strict=True)),"Lift error")
    return sol[2],dict(free=free,pivots=pivots,signs=signs)


def reaches(L,U,G,A,B):
    room = U-L-G
    deficit = max(A-L-G/2,U-G/2-B)
    require(0<=deficit<=room,"Wrong extremal face")
    return None if not deficit else room//deficit


def compute(X,B,y,center,L,U,mixed):
    n,k = len(X),len(P)
    rows,noise,_ = stack(X,B,y,L,U,k)
    h = inverse([x+[b[j] for j in mixed["free"]] for x,b in zip(rows,noise,strict=True)])[2]
    require(all(a==-b for a,b in zip(h[:n],h[n:],strict=True)),"Unequal dual")
    lam = [2*v for v in h[:n]]
    require([dot(lam,col) for col in zip(*X,strict=True)]==[0,0,1,0],"Wrong direction")
    a = [dot(lam,c) for c in zip(*B,strict=True)]
    slack = [j for j in range(k,len(a)) if a[j]==0]
    require(len(slack)==n-4,"Nonunique differences")
    dz = [F(0)]*k+[F(-1 if v>0 else 1 if v<0 else 0) for v in a[k:]]
    inv = inverse([x+[b[j] for j in slack] for x,b in zip(X,B,strict=True)])
    rhs = [-dot(row,dz) for row in B]
    delta = [dot(r,rhs) for r in inv]
    for j,d in zip(slack,delta[4:],strict=True):
        dz[j] = d
    require(max(map(abs,dz))<=1 and delta[2]==sum(map(abs,a[k:])),"Dual gap")
    require(all(dot(x,delta[:4])+dot(row,dz)==0 for x,row in zip(X,B,strict=True)),"Direction")
    G = 2*delta[2]
    require(U-L+G==2*F(mixed["value"]),"Not the binary optimum")
    active = [j for j,v in enumerate(dz) if abs(v)<1]
    (A,left),(C,right) = [solve_mean(X,B,y,center,delta[:4],dz,active,s) for s in (-1,1)]
    require(L+G/2<=A<=(L+U)/2<=C<=U-G/2,"Center order")
    maximum = reaches(L,U,G,A,C)
    require(maximum is None or maximum>=2,"Binary issue")
    return dict(gap=str(G),lower=str(A),upper=str(C),width=str(U-L),maximum=maximum,
                lower_basis=left,upper_basis=right,zero_cost=slack)


def run(write):
    src = pins(*SOURCE,"ALPHABET196.md","alphabet196.py","questions.json","verification.json")
    data = check("public.json")["packets"]
    f = check("predictions.json")
    q = check("questions.json")["rows"]
    jobs = list(enumerate(zip(data,f["rows"]["moving"],f["fits"],q,strict=True)))
    results = {}
    for i,(packet,row,fit,t) in (jobs if write else jobs[::-1]):
        if t["mixed"] is None:
            continue
        X,B,y,est,_ = problem(packet,row["fit"]["wide"],fit["values"]["shared"])
        L,U = interval(t["boxes"][2])
        try:
            r = compute(X,B,y,est,L,U,t["mixed"])
            print(i,r["maximum"],float(F(r["gap"])),flush=True)
        except ValueError as err:
            r = dict(error=str(err))
            print(i,str(err),flush=True)
        results[str(i)] = r
    valid = [r["maximum"] for r in results.values() if "maximum" in r]
    counts = {str(m):sum(v is None or v>=m for v in valid) for m in (2,3,4,5,6,8,10,16)}
    tests = dict(binary=counts["2"]==len(results),three=counts["3"]>0,eight=counts["8"]<len(valid))
    print(counts,Counter(valid),tests)
    finish("alphabet.json",src,write,records=results,counts=counts,tests=tests,
           unresolved=len(results)-len(valid),scope="Equality in the upper bound, conditional linear problem.")


if __name__ == "__main__":
    run(options(__doc__).write)
