"""Open the key and audit local, spatial and analytic predictions.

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
key=load("key")
first=coeff(load("heard"))
det=load("laws")
fore=load("forecast")
result=load("decode")
curves=load("curves")
hidden=load("hidden")
analytic=load("predicted")
def entries(i):
    d,m,h,k=key[i]
    return [d,m+k*h,m-k*h]
truth=[[i,key.index([d,m,h,2]),key.index([d,m,h,3])] for i,(d,m,h,k) in enumerate(key) if k==1 and [d,m,h,2] in key and [d,m,h,3] in key]
found=[s["order"] for s in fore["sets"]]
need(len(truth)==8 and sorted(truth)==sorted(found) and len(det["accepted"])==8,"groups")
def exact(d,a,b,n):
    q=next(p for p in range(2,n+1) if n%p==0)
    k=0
    while n%q==0:
        k+=1
        n//=q
    if n!=1 or q==d:
        return F(0)
    for y in range(1,isqrt(4*q//d)+1):
        x=isqrt(4*q-d*y*y)
        if x*x+d*y*y==4*q:
            def cos(j):
                c,e=1,0
                for _ in range(2*j*k):
                    c,e=c*x-d*y*e,e*x+c*y
                return F(2*c,k*(4*q)**(j*k))
            return cos(a)-cos(b)
    return F(0)
def rr(t):
    return R(t.numerator)/t.denominator
indices=[entries(i) for i in range(len(key))]
for i,(d,a,b) in enumerate(indices):
    need(result["options"][i]==[[d,a,b]],"arithmetic")
    for q,v in first[i].items():
        need(v.overlaps(rr(exact(d,a,b,q))),"tape extraction")
    for method in ("one","both"):
        t=curves[i][method]
        need(not t["censored"] and not t["tails"] and t["pairs"]==[[a,b]],"phase")
def pattern(ids):
    a,b,c=[indices[i][1:] for i in ids]
    x,y=a
    return x+y==sum(b)==sum(c) and b[0]-b[1]==2*(x-y) and c[0]-c[1]==3*(x-y) and x+y>4*(x-y)
phase=[list(r) for r in permutations(range(len(key)),3) if pattern(r)]
groups=[r for r in phase if sorted(r) in det["triples"]]
need(sorted(groups)==sorted(truth),"independent join")
print("phase proposals",len(phase),"both",len(groups))
local=[]
veto=[]
repeat=[]
for rec in fore["sets"]:
    i,j,k=rec["order"]
    d,m,h,_=key[i]
    p=rec["prime"]
    need(d==4*p-1,"first norm")
    def c(n,l):
        return exact(d,m+l*h,m-l*h,n)
    u=c(p,2)/c(p,1)
    need(R(rec["forecast"][str(p)]["slope"]).overlaps(rr(u)),"slope")
    for n,f in rec["forecast"].items():
        n=int(n)
        v=R(f["next"])
        e=rr(c(n,4))
        need(v.overlaps(e),"fourth")
        local.append(abs(v-e).upper())
        repeat.append(first[k][n].overlaps(e))
    for n,t in rec["veto"].items():
        n=int(n)
        y=(c(n,2)-u*c(n,1))/(1+abs(u))
        need(R(t).overlaps(rr(y)),"project")
        veto.append(not R(t).contains(0))
N=50000
P=set(range(2,N+1))
for p in range(2,isqrt(N)+1):
    if p in P:
        P.difference_update(range(p*p,N+1,p))
@lru_cache(None)
def ideals(d):
    rows={}
    for y in range(1,isqrt(4*N//d)+1):
        for x in range(1 if y%2 else 2,isqrt(4*N-d*y*y)+1,2):
            q=(x*x+d*y*y)//4
            if q in P and q!=d:
                need(q not in rows,"prime duplication")
                rows[q]=(C(x,y*R(d).sqrt())**2/(4*q),(-C(3,".7")*R(q).log()).exp())
    return list(rows.values())
def euler(d,a,b):
    z=C(1)
    for root,x in ideals(d):
        z*=((1-(root**b).real*2*x+x*x)/(1-(root**a).real*2*x+x*x))
    rem=R(2)/N**2
    return box(z,abs(z)*(rem.exp()-1))
errs=[]
sham=[]
rev=[]
independent=[]
peaks=[]
per=[]
for row in analytic["rows"]:
    i=row["order"][0]
    d,m,h,_=key[i]
    a,b=m+4*h,m-4*h
    need(row["D"]==d and row["indices"]==[a,b],"hidden laws")
    g=hidden[str(i)]
    for x,y in zip(row["theta"],g["theta"],strict=True):
        need(R(x).overlaps(R(y)),"unfold")
        peaks.append(abs(R(x)-R(y)).upper())
    u=euler(d,a,b)
    w=unpack(row["answer"][0])
    need(u.overlaps(w),"direct Euler")
    independent.append(abs(u-w).upper())
    for x,y,z in zip(row["answer"],g["values"],row["repeat_third"],strict=True):
        x,y,z=map(unpack,(x,y,z))
        need(x.overlaps(y),"reflected ratio")
        errs.append(abs(x-y).upper())
        sham.append(abs(z-y).lower())
        rev.append(abs(1/x-y).lower())
    per.append(dict(d=d,m=m,h=h,ids=row["order"],target=[a,b]))
tol=R("1e-8")
def summary(a):
    return dict(count=len(a),largest=put(max(a)),smallest=put(min(a)),below=sum(t<tol for t in a))
out=dict(truth=per,phase_candidates=len(phase),joint=len(groups),triples=len(det["triples"]),
         local=summary(local),projected=len(veto),other_nonzero=sum(veto),repeat_local=sum(repeat),
         ratios=summary(errs),repeat=summary(sham),reverse=summary(rev),euler=summary(independent),
         spatial=summary(peaks),dupes=sum(fore["duplicate_substitutions"]))
print({k:v for k,v in out.items() if k!="truth"})
save("grade",out)
