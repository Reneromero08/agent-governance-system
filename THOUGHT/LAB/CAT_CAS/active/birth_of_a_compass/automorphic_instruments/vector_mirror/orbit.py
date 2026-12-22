"""Exact countermodels in the determinant-one orbit and the Gauss constraint.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
from collections import Counter
def check(key,t,observed,forecast,m):
    c,p,h,L=key
    n=len(L)
    D=8*c-1
    def form(x,y):
        return (2*x*x+x*y+c*y*y)%p
    def det(i,j):
        x,y=L[i]
        a,b=L[j]
        return (x*b-a*y)%p
    forms={tuple(form(a*x+b*y,r*x+s*y) for x,y in L)
           for a,b,r,s in product(range(p),repeat=4) if (a*s-b*r)%p==1}
    ids=range(n)
    alpha,beta,gamma=t["queries"]
    q=tuple(forecast["labels"])
    need(q in forms and observed["third"]==q[gamma] and D==observed["D"],"reconstruction")
    need(observed["square"]==det(alpha,beta)**2%p,"phase calibration")
    counts=Counter()
    fixed=[]
    for a,b in product(ids,repeat=2):
        if det(a,b)==0:
            continue
        for j in t["products"][a][b]:
            y=[f for f in forms if f[a]==q[a] and f[b]==q[b]]
            actual={(f[j]-f[a]-f[b])%p for f in y}
            predicted={i for i in range(p) if (i*i-4*q[a]*q[b]+D*det(a,b)**2)%p==0}
            need(actual==predicted and len(y)==len(predicted),"ambiguity count")
            counts[len(y)]+=1
            if (a,b,j)==(alpha,beta,gamma):
                fixed=sorted(actual)
    need(fixed==observed["candidates"],"original choices")
    need(len(forms)>p*p,"pigeonhole test for split system")
    # Recover the determinant from reflection of chirped origin columns.
    M=Mat([[R(x) for x in row] for row in m["matrix"]])
    o=t["origin"]
    def phase(v):
        return C(0,-2*R.pi()*(v%p)/p).exp()
    matches=set(range(1,p))
    signs=[]
    for r in range(1,p):
        w=spin(M,[M[i,o]*phase(r*q[i]) for i in ids])
        gain=w[o]/M[o,o]
        sign,=[i for i in (-1,1) if gain.contains(i)]
        signs.append(sign)
        matches={d for d in matches if all(w[i].overlaps(
            sign*M[i,o]*phase(-pow(r*d,-1,p)*q[i])) for i in ids)}
    need(matches=={D%p} and signs==[1]*(p-1),"finite Gaussian transform")
    res=dict(modulus=p,actions=len(forms),pairs={str(i):counts[i] for i in (1,2)},
        fixed=fixed,discriminants=sorted(matches),gauss_signs=signs)
    print(res)
    return res
save("orbit",[check(*r) for r in zip(*map(load,["keys","acts","branch","guess","mirrors"]),strict=True)])
