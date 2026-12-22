"""Recover an arithmetic dictionary from each single observed channel.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
from fractions import Fraction as F
guard(["heard","forecast"],"decode")
def reduced(d):
    return [(a,b,(b*b+d)//(4*a)) for a in range(1,isqrt(d//3)+1)
            for b in range(-a,a+1) if (b*b+d)%(4*a)==0 and (b*b+d)>=4*a*a
            and (b>=0 or (-b<a and b*b+d!=4*a*a))]
fields=[d for d in range(7,201,4) if all(d%p for p in range(2,isqrt(d)+1)) and len(reduced(d))==1]
@lru_cache(None)
def mono(d,n,j):
    p=next(p for p in range(2,n+1) if n%p==0)
    t=n
    k=0
    while t%p==0:
        t//=p
        k+=1
    if t!=1:
        return F(0)
    if p==d:
        return F((-1)**(j*k),k)
    for y in range(1,isqrt(4*p//d)+1):
        x=isqrt(4*p-d*y*y)
        if x*x+d*y*y==4*p:
            r=F(x*x,p)-2
            a,b=2,r
            for _ in range(j*k):
                a,b=b,r*b-a
            return a/k
    return F(2,k) if k%2==0 else F(0)
def val(d,i,j,n):
    f=mono(d,n,i)-mono(d,n,j)
    return R(f.numerator)/f.denominator
def options(row):
    ns=sorted(row,key=lambda n:row[n].contains(0))
    cand=[(d,i,j) for d in fields for i in range(1,25) for j in range(1,25) if i!=j]
    first=None
    for n in ns:
        cand=[(d,i,j) for d,i,j in cand if row[n].overlaps(val(d,i,j,n))]
        if first is None:
            first=len(cand)
    return [list(c) for c in cand],first
def combine(ids):
    sol=[]
    for (d,i,j),(e,l,r),(f,v,z) in product(*(choices[n] for n in ids)):
        if d!=e or e!=f or (i+j)%2:
            continue
        m,h=(i+j)//2,(i-j)//2
        if m>4*h>0 and (l,r,v,z)==(m+2*h,m-2*h,m+3*h,m-3*h):
            sol.append([d,m,h])
    return sol
choices=[]
first=[]
for row in coeff(load("heard")):
    c,t=options(row)
    choices.append(c)
    first.append(t)
fits=[dict(order=r["order"],laws=combine(r["order"])) for r in load("forecast")["sets"]]
print("field menu",fields,"first only",first,"all",list(map(len,choices)),"groups",list(len(f["laws"]) for f in fits))
save("decode",dict(fields=fields,options=choices,single_frequency_counts=first,groups=fits))
