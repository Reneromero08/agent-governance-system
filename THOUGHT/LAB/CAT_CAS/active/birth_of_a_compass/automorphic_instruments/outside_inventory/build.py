"""Construct the ray family without viewing any held replies.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from core import *


def build():
    table=old()
    ps=[p for p in primes(2,N) if split(p)]
    r=len(ps)
    qs=[p for p in primes(N+1,100000) if p%4==1 and split(p)][:2*r]
    need(len(qs)==2*r,"pool")
    aux=list(map(auxiliary,qs))
    cols=[0]*len(qs)
    matrix=[]
    for i,p in enumerate(ps):
        u,v=generator(p,direction(table,p)[0])
        row=[phase(q,u,v) for q in aux]
        matrix.append(row)
        w=mask(p,qs)
        for j,x in enumerate(row):
            need(x%2==(w>>j)&1,"quartic square")
            cols[j]|=(x%2)<<i
    B=Basis()
    pivots=[]
    for j,col in enumerate(cols):
        if B.add(col,1<<j)[0]:
            pivots.append(j)
    need(len(pivots)==r,"insufficient rank")
    free=((1<<len(qs))-1)^sum(1<<j for j in pivots)
    target=0
    for j in signs(free):
        target^=cols[j]
    odd=free|B.solve(target)
    sums=[sum(row[j] for j in signs(odd)) for row in matrix]
    need(all(t%2==0 for t in sums),"binary lift")
    high=B.solve(sum((x//2%2)<<i for i,x in enumerate(sums)))
    exps=[((odd>>j)&1)+2*((high>>j)&1) for j in range(len(qs))]
    need(all(sum(t*e for t,e in zip(row,exps))%4==0 for row in matrix),"phase lock")
    C=Basis()
    kernel=[]
    for j in signs(odd):
        new,z=C.add(cols[j],1<<j)
        if not new:
            kernel.append(z)
    need(len(kernel)>0 and all(cols[j] for j in signs(odd)),"invisible or absent")
    f=prod(q for q,e in zip(qs,exps) if e)
    j=next(signs(odd))
    p=ps[next(signs(cols[j]))]
    return dict(local=[list(x) for x in zip(qs,exps)],kernel=kernel,
                prefix_rank=r,odd=odd.bit_count(),odd_rank=len(C.B),dimension=len(kernel),
                modulus=str(f),level=str(D*f*f),prefix_control=[qs[j],p])


if __name__=="__main__":
    result=build()
    print({k:v for k,v in result.items() if k not in ("level","modulus","kernel","local")})
    print("digits",len(result["level"]))
    save("family",result)
