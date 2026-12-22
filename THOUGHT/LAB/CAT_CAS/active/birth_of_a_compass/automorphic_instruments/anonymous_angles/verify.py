"""Independent rational determinant and three-observation audit.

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
from hashlib import sha256
def exact(d,m,h,n):
    q=next(p for p in range(2,n+1) if not n%p)
    k=0
    while n%q==0:
        k+=1
        n//=q
    need(n==1 and q!=d,"split power")
    y=next(b for b in range(1,isqrt(4*q//d)+1) if isqrt(4*q-d*b*b)**2==4*q-d*b*b)
    x=isqrt(4*q-d*y*y)
    t=F(x*x-d*y*y,2*q)
    a,b=F(2),t
    seq=[a,b]
    for _ in range((m+4*h)*k-1):
        seq.append(seq[-1]*t-seq[-2])
    v=[(seq[(m+h*j)*k]-seq[(m-h*j)*k])/k for j in range(1,5)]
    return v
def boxf(f):
    return R(f.numerator)/f.denominator
rows=load("triples")
key=load("key")
data=coeff(load("heard"))
claims=load("forecast")
aux=load("grade")
index=[]
for i,r in enumerate(rows):
    d,m,h,k=key[i]
    need(r["survivors"]==[[d,m+h*k,m-h*k]],"compact ID")
    index.append(r["survivors"][0])
groups=[]
for i,j,k in permutations(range(len(index)),3):
    d,x,y=index[i]
    if (x+y)%2:
        continue
    m,h=(x+y)//2,(x-y)//2
    if m>4*h>0 and index[j]==[d,m+2*h,m-2*h] and index[k]==[d,m+3*h,m-3*h]:
        groups.append([i,j,k])
need(sorted(groups)==sorted(s["order"] for s in claims["sets"]),"compact groups")
count=0
false=0
for case in claims["sets"]:
    i,j,k=case["order"]
    d,m,h,_=key[i]
    for name,r in case["forecast"].items():
        n=int(name)
        a,b,c,f=exact(d,m,h,n)
        need(a*c-b*b==b*f-c*c==-a*a and a!=0,"area")
        false+=int(b*b-c*c+b*f!=0)
        need(R(r["next"]).overlaps(boxf(f)),"fresh term")
        u,v,w=data[i][n],data[j][n],data[k][n]
        need((u*w-v*v).overlaps(v*boxf(f)-w*w),"observation")
        count+=1
need(count==48 and false>0,"area checks")
ratios=[abs(R(x)/R(y)-1).upper() for r in load("predicted")["rows"]
        for x,y in zip(r["theta"],load("hidden")[str(r["order"][0])]["theta"],strict=True)]
need(max(ratios)<R("1e-20"),"relative spatial")
need(aux["ratios"]["below"]==24 and aux["euler"]["below"]==8 and aux["repeat"]["below"]==aux["reverse"]["below"]==0,"forecast grades")
need(not any(claims["duplicate_substitutions"]) and len(claims["duplicate_substitutions"])==48,"duplicates")
need(all(v==1 for v in load("decode")["single_frequency_counts"]),"dictionary shortcut")
s=Path("grade.py").read_text().replace(" and [d,m,h,2] in key and [d,m,h,3] in key","")
need(sha256(s.encode()).hexdigest()==Path("initial_score.pin").read_text().split()[0],"scorer history")
out=dict(sets=groups,records=len(index),areas=count,rejected_counterexamples=false,
         max_bound_D=max(r["last_D"] for r in rows),max_bound_b=max(r["last_b"] for r in rows),
         max_relative=put(max(ratios)),lattice_survivors=[sum(r["sizes"][i] for r in rows) for i in range(4)])
save("verified",out)
print(out)
