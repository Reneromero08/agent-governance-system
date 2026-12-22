"""Recover the primitive arithmetic, then choose two spatial interventions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
"""
from units import *
from itertools import combinations
from functools import lru_cache
def lift(tape,p,a):
    ans=[0]
    for j in range(1,len(tape)):
        if j%p:
            ans.append(tape[j])
        else:
            need(tape[j]==0,"mask")
            ans.append(a*ans[j//p]-(p*ans[j//p//p] if j%(p*p)==0 else 0))
    need(all(abs(x)<=2*n*n for n,x in enumerate(ans)),"growth grammar")
    return ans
def value(coeff,y):
    q=(-2*pi*y).exp()
    h=arb(0)
    for x in coeff[:0:-1]:
        h=q*(h+x)
    m=len(coeff)
    ratio=q*(arb(m+1)/m)**2
    need(ratio<1,"tail")
    return h+arb(0,(2*m*m*q**m/(1-ratio)).upper())
def probes(p,coeff,j):
    return [value(coeff,arb(j)*p**i/(8*p)) for i in range(3)]
def det(A,B):
    return A[1]*B[2]-A[2]*B[1]
def choose(tape,row):
    n,p=row["N"],row["p"]
    need(row["k"]==2 and tape[1]==1,"weight-two transfer")
    options=[]
    for a in range(-isqrt(4*p),isqrt(4*p)+1):
        coeff=lift(tape,p,a)
        y=2/arb(n).sqrt()
        if (value(coeff,1/(n*y))-row["eps"]*4*value(coeff,y)).contains(0):
            options.append(a)
    need(len(options)==1,"primitive ambiguity")
    a=options[0]
    coeff=lift(tape,p,a)
    rows={j:probes(p,coeff,j) for j in range(1,9)}
    score=lambda pair:abs(det(*(rows[j] for j in pair))).lower()
    pairs=list(combinations(rows,2))
    best=max(pairs,key=score)
    need(score(best)>0 and det(rows[best[0]],rows[best[0]]).contains(0),"rank control")
    return dict(js=list(best),a=a,det=box(score(best)),fixed=box(score((1,2))))
if __name__=="__main__":
    protect(["scales","masked"],"queries")
    memo={}
    answers=[]
    for t,r in zip(get("masked"),get("scales"),strict=True):
        k=str([t,r])
        if k not in memo:
            memo[k]=choose(t,r)
        answers.append(memo[k])
    record("queries",answers)
    print("distinct plans",sorted({tuple(r["js"]) for r in answers}),
          "min determinant",min(r["det"][0] for r in answers)/Z)
