"""Solve the phase incidence equation without the coefficient tape.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
"""
from scale import *
@lru_cache(None)
def local(k,p,j):
    z=acb(p)**(-timed(times[j])+1-k//2)
    return (1+p**(k-1)*z*z).conjugate(),z.conjugate()
def solve(g):
    vals=[readball(t) for t in g]
    need(all(abs(x)>0 for x in vals),"nonzero")
    choices=[]
    for k in range(2,13,2):
        for n in range(2,401):
            if not prime(n):
                continue
            h=[factor(k,n,j)*vals[j] for j in range(2)]
            for p in range(2,isqrt(1600//n)+1):
                if p==n or not prime(p):
                    continue
                u,v=local(k,p,0)
                c,d=h[0]*u,h[0]*v
                for sign in (1,-1):
                    x,y=(c.imag,d.imag) if sign==1 else (c.real,d.real)
                    need(abs(y)>0,"singular cleared equation")
                    r=x/y
                    need(r.rad()<arb(1)/3,"trace width")
                    a=r.unique_fmpz()
                    if a is None or int(a)**2>4*p**(k-1):
                        continue
                    a=int(a)
                    u,v=local(k,p,1)
                    t=h[1]*(u-a*v)
                    if (t-sign*t.conjugate()).contains(0):
                        choices.append(dict(k=k,N=n,p=p,eps=sign,B=n*p*p,trace=a))
    need(len(choices)==1,"unique actual "+str(choices))
    return choices[0]
if __name__=="__main__":
    protect(["actual"],"resolved")
    memo={}
    output=[]
    for g in get("actual"):
        if str(g) not in memo:
            try:
                old=infer(g)
            except ValueError as exc:
                need(str(exc)=="ambiguous phase","control")
                old=None
            memo[str(g)]=dict(scalar=old,primitive=solve(g))
        output.append(memo[str(g)])
    record("resolved",output)
    print(len(memo),"scalar singletons",sum(v["scalar"] is not None for v in memo.values()))
