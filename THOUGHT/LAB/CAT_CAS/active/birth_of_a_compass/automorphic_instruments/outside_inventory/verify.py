"""Independent spatial evaluation, rank and forecast audit.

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
from collections import Counter
from flint import nmod_mat
from math import expm1


def phase5(F,table):
    a,b,c=F
    # z belongs to I P5 iff z*conjugate(I)/a lies in P5.
    def line(x,y):
        return (2*a*x+(b-3)*y)%5==0 and ((b+3)*x+2*c*y)%5==0
    choices=[j for j in range(5) if line(j,1)]
    if line(1,0):
        need(not choices,"two lines")
        A,B,C=a//5,b,c*5
    else:
        j,=choices
        A,B,C=(a*j*j+b*j+c)//5,2*a*j+b,a*5
    need(4*A*C-B*B==D,"sublattice")
    while A>C or abs(B)>A:
        if A>C:
            A,B,C=C,-B,A
        else:
            u=(B+A)//(2*A)
            B,C=B-2*u*A,C-u*B+u*u*A
    label=table[(A,abs(B),C)]
    vals=[x for x in range(5) if min(x,5-x)==table[F] and (1+x)%5 in (label,(-label)%5)]
    x,=vals
    return x


def small_generator(F):
    a,b,c=F
    M=4*a**5
    for v in range(isqrt(M//D)+1):
        if gcd(a,v)>1:
            continue
        m=M-D*v*v
        t=isqrt(m)
        if t*t==m:
            for u in (t,-t):
                if (u-v*b)%(2*a)==0:
                    return u,v
    raise ValueError("principal power")


def characters(family,changes):
    factors=[]
    for j,(q,e) in enumerate(family["local"]):
        if not e:
            continue
        need(prime(q) and q%4==1 and q>N,"auxiliary")
        t=next(v for v in range(q) if (v*v+D)%q==0)
        i=next(v for v in range(2,q) if pow(v,(q-1)//2,q)!=1)
        h=pow(i,(q-1)//4,q)
        L={pow(h,k,q):k for k in range(4)}
        factors.append((q,t,L,e,(-e)%4 if changes>>j&1 else e))
    def both(u,v):
        total=hidden=0
        for q,t,L,e,f in factors:
            # Evaluate both coordinates separately instead of a quotient.
            d=L[pow(u+v*t,(q-1)//4,q)]-L[pow(u-v*t,(q-1)//4,q)]
            total+=d*e
            hidden+=d*f
        return total%4,hidden%4
    return both


def spatial(table,cap):
    shells={}
    for F in table:
        a,b,c=F
        for x in range(isqrt(2*cap//a)+1):
            y0=isqrt(4*a*cap//D)
            for y in range(-y0 if x else 1,y0+1):
                n=a*x*x+b*x*y+c*y*y
                if n<=cap:
                    shells.setdefault(n,[]).append((F,2*a*x+b*y,y))
    return shells


def reduce5(v):
    return [v[i]-v[4] for i in range(4)]+[0]


def times(a,b):
    return reduce5([sum(a[i]*b[(k-i)%5] for i in range(5)) for k in range(5)])


def exact_prefix(table,shells):
    unit=[1,0,0,0,0]
    values=[[0]*5]
    for n in range(1,N+1):
        v=[0]*5
        for F,u,y in shells.get(n,[]):
            t=table[F]
            v[t]+=1
            if F[0]!=1:
                v[(-t)%5]+=1
        values.append(reduce5(v))
    need(values[1]==unit,"normalization")
    for p in primes(2,N):
        eps=1 if split(p) else -1
        for m in range(1,N//p+1):
            expect=times(values[m],values[p])
            if m%p==0:
                expect=[x-eps*y for x,y in zip(expect,values[m//p])]
            need(values[p*m]==expect,"recurrence")
    checks=next(r for r in load("../hidden_euler/rigidity") if r["d"]==D)
    trials=0
    for part in checks["multiplicativity"]:
        p=part["p"]
        for n in part["pivots"][1:]:
            need(values[p*n]==times(values[p],values[n]),"coprime")
            trials+=1
    return trials


def run():
    family=load("family")
    key,q,pub,out=map(load,["target","questions","replies","forecast"])
    need(key["bits"]==out["bits"] and key["answers"]==out["answers"],"blind")
    qs=[p for p,e in family["local"] if e%2]
    need(len(set(qs))==len(qs) and all(not(key["change"]>>j&1) or e%2
         for j,(p,e) in enumerate(family["local"])),"support")
    need(int(family["level"])==D*prod(p for p,e in family["local"] if e)**2,"conductor")
    table=old()
    both=characters(family,key["change"])
    laws={F:(phase5(F,table),both(*small_generator(F))) for F in table}
    shells=spatial(table,LIMIT)
    def pair(p):
        F,u,v=shells[p][0]
        j,base=laws[F]
        ans=[]
        for x,y in zip(both(u,v),base):
            # Ideal (z)/I has label -j. Conjugation leaves the trace unchanged.
            h=(5*(x-y)-4*j)%20
            ans.append(min(h,20-h))
        return ans
    ps=[p for p in primes(2,N) if split(p)]
    phases=load("../hidden_euler/basis")
    idx=next(i for i,m in enumerate(load("../hidden_euler/extension")) if m["d"]==D)
    addr=load("../hidden_euler/extension")[idx]["rootlinks"]
    for p,j in zip(primes(2,N),addr):
        if split(p):
            k=phases[idx]["phase"][1][j]//5
            need(pair(p)==[4*k,4*k],"prefix")
        else:
            need(p not in shells,"inert")
    trials=exact_prefix(table,shells)
    def residues(p):
        # Reciprocal Legendre symbols, since q is 1 mod 4.
        return [int(pow(t,(p-1)//2,p)==p-1) for t in qs]
    rows=[residues(p) for p in ps]
    rank=nmod_mat(rows,2).rank()
    k=len(qs)-rank
    need(k==family["dimension"]==len(q["chosen"]),"kernel")
    cov=nmod_mat(rows+[residues(p) for p,w in q["chosen"]],2).rank()
    need(cov==len(qs),"not separated")
    control,t=family["prefix_control"]
    need(residues(t)[qs.index(control)]==1 and pair(t)[0]!=5,"flip")
    zeros=[]
    for p in q["zero_candidates"]:
        if pair(p)==[5,5]:
            zeros.append(p)
    need(len(zeros)>0,"zero control")
    expected=pub["asked"]+[list(t) for t in zip(pub["baseline"],key["answers"])]
    changed=0
    for (p,w),(a,b) in zip(q["chosen"]+q["held"],expected,strict=True):
        need(pair(p)==[a,b],"spatial")
        need(a!=5 and min(a,10-a)==min(b,10-b),"magnitude")
        changed+=int(a!=b)
    held=sum(a!=b for a,b in zip(pub["baseline"],key["answers"]))
    upper={}
    for s in (2.5,3.5,4.5):
        bound=4*N**(1-s)/((s-1)*(1-(N+1)**(-s)))
        upper[str(s)]=expm1(bound)
    return dict(prefix=N,checks=trials,rank=rank,odd=len(qs),joint_rank=cov,
                digits=len(family["level"]),completions=str(2**k),absolute_candidates=str(2**k),
                signed_questions=k,held_correct=len(key["answers"]),copy_correct=len(key["answers"])-held,
                zeros=zeros,agreeing_split_primes=len(ps),asked_changed=changed-held,
                spatial_challenges=len(expected),relative_error_upper_display=upper)


if __name__=="__main__":
    result=run()
    print(result)
    save("evidence",result)
