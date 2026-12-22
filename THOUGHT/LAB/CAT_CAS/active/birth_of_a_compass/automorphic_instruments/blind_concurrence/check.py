"""Independent eta expansion, direct right-hand deletion and twisted Mellin verification.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family
"""
import sys,json
from pathlib import Path
from functools import cache
from itertools import combinations
from flint import arb,acb,ctx,acb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import read,save,guard,need,signal
ctx.prec=204

from hashlib import sha256
from collections import Counter
from math import isqrt
import compass as C
ctx.prec=235
K=3000
R=acb(arb(11)/2,arb(7)/10)
P=(2,3,5,7,11,13,17)
points=[acb(arb(1)/2,arb(t)/5) for t in (2,7,13)]+[acb(arb(n)/100,arb(191)/100) for n in (37,63)]
M=arb.pi()*2


def roster():
    return sorted([n,q,b,m] for n in (1,11,14,15) for m in (1,35,-36,36)
                  for q,b in [(1,0),(5,-1),(5,1),(13,-4),(13,4)] if n!=15 or q!=5)


@cache
def eta(n):
    ds={1:[1]*24,11:[1,11]*2,14:[1,2,7,14],15:[1,3,5,15]}[n]
    need(sum(ds)==24,"leading exponent")
    a=[0]*(K+1)
    for d in ds:
        for i in range(d,K+1,d):
            for j in range(i,K+1,i):
                a[j]-=i
    f=[0,1]
    for j in range(2,K+1):
        z=sum(a[i]*f[j-i] for i in range(1,j))
        need(z%(j-1)==0,"integrality")
        f.append(z//(j-1))
    return f


@cache
def independent(n,q,b):
    k=12 if n==1 else 2
    table=[acb(1)]
    if q>1:
        root=acb(0,M*(1 if b>0 else -1)/(4 if q==5 else 3)).exp()
        table=[acb(0) for _ in range(q)]
        j=1
        for i in range(q-1):
            table[j]=root**i
            j=j*2%q
        need(all(abs(z)>0 for z in table[1:]),"character")
    def gauss(sign):
        return sum(x*acb(0,M*t*sign/q).exp() for t,x in enumerate(table))
    eps=table[-n%q]*gauss(1)/gauss(-1).conjugate()
    need(abs(eps).contains(1),"normalization")
    f=eta(n)
    a=[acb(0)]+[f[j]*table[j%q]/arb(j)**(arb(k-1)/2) for j in range(1,K+1)]
    return a,k,eps


@cache
def completed(n,q,b,j):
    a,k,eps=independent(n,q,b)
    c=M/(arb(n).sqrt()*q)
    s=points[j]
    r=arb(k-1)/2
    limit=20*(isqrt(n*q*q)+1)+40
    def side(t,v,dual):
        total=acb(0)
        for i in range(1,limit):
            if a[i].is_zero():
                continue
            u=acb(i*c)
            total+=(a[i].conjugate() if dual else a[i])*(u*t).gamma_upper(r+v)/u**v
        x=c*t*limit
        ratio=(arb(limit+1)/limit)**(1+k//2)*(-c*t).exp()
        need(x>k and ratio<1,"tail")
        error=2*limit*(1+1/c)*x**(k//2)*(-x).exp()/(1-ratio)
        e=arb(0,error.upper())
        return total+acb(e,e)
    return (side(arb(6)/5,s,False)+eps*side(arb(5)/6,1-s,True))*acb(c)**s/(s+r).gamma()


def copies(m):
    if m==1:
        return {1:1}
    if m==35:
        return {1:1,35:-1}
    return {1:1,6:arb(1 if m>0 else -1)/3,36:1}


def full(key,j):
    n,q,b,m=key
    return completed(n,q,b,j)*sum(w*acb(h)**(arb(1)/2-points[j]) for h,w in copies(m).items())


@cache
def right(n,q,b):
    a,_,_=independent(n,q,b)
    out={}
    z=[a[i]/acb(i)**R for i in range(1,K+1)]
    # The upper bound n on normalized coefficients gives sum i^-4.5.
    tail=arb(0,(arb(K)**(-arb(7)/2)*2/7).upper())
    for p in (0,)+P:
        out[p]=sum(x for j,x in enumerate(z,1) if p==0 or j%p)+acb(tail,tail)
    return out


def rect(pair):
    return acb(*(arb(a).union(arb(b))/10**14 for a,b in pair))


def diameter(box):
    return sum((b-a)**2 for a,b in box)**0.5/10**14


def record_control(r,key):
    if r.get("reason"):
        return r["reason"]
    return "same law" if r["law"]==true_law(key) else "wrong law"


def true_law(key):
    n,q,b,m=key
    return [12 if n==1 else 2,n*q*q*abs(m)]


def check():
    need(sha256(Path("answers.json").read_bytes()).hexdigest()=="eeb0e83f55952b0f5d5a0a5348a5a33d052994dde172032f2b2253e72249406f","seal")
    keys=read("keys")
    need(sorted(keys)==roster() and len(keys)==72,"panel")
    gas=read("gas")
    counts,errors,baseline,splice,other,deg=map(lambda _:Counter(),range(6))
    widths={}
    def verified(name,box,truth):
        widths[name]=max(widths.get(name,0.),diameter(box))
        counts[name]+=1
        if not rect(box).contains(truth):
            errors[name]+=1
    min_switch=1e20
    worst_right=0.
    for key,row,request,answers,reply in zip(keys,gas,read("requests"),read("answers"),read("reply"),strict=True):
        n,q,b,m=key
        a,k,eps=independent(n,q,b)
        need(all(answers[x]==v for x,v in request.items()),"request drift")
        clean=[p for p in P if abs(m)%p]
        groups=list(map(list,combinations(clean,5)))
        counts["rows"]+=1
        counts["opening readings"]+=sum(map(len,row))
        counts["additional readings"]+=len(reply)
        if answers.get("groups")!=groups:
            errors["group inventory"]+=1
        if answers.get("law")!=true_law(key):
            errors["law"]+=1
        if key[2]:
            counts["complex twist"]+=1
        verified("epsilon",answers["epsilon"],eps*(-1 if m==35 else 1))
        for j,box in enumerate(answers["opening"]):
            verified("opening L",box,full(key,j))
        for j,name in enumerate(("anchor","answer"),3):
            verified(name,answers[name],full(key,j))
        if diameter(answers["answer"])>=1e-7:
            errors["precision"]+=1
        far=right(n,q,b)
        copy=sum(w*acb(h)**(arb(1)/2-R) for h,w in copies(m).items())
        for p in clean:
            ar,br=answers["local"][str(p)]
            A=-a[p]
            B=acb(0) if n%p==0 or q%p==0 else acb(0,M*2*b*next(i for i in range(max(1,q-1)) if pow(2,i,q)==p%q)/max(1,q-1)).exp()
            deg["degree 2" if abs(B)>0 else "degree 1" if abs(A)>0 else "degree 0"]+=1
            verified("A",ar,A)
            verified("B",br,B)
            u=acb(p)**(-R)
            residual=abs(copy*(far[p]-far[0]*(1+u*rect(ar)+u*u*rect(br))))
            worst_right=max(worst_right,float(residual.upper()))
            counts["right tests"]+=1
            if not residual.contains(0) or not residual<arb("1e-9"):
                errors["right deletion"]+=1
        # Did the received packets match the true unmasked wave and local factors?
        for p,line in zip(P,row,strict=True):
            allobs=list(enumerate(line))
            if p in request["ask"]:
                allobs.append((3,reply[request["ask"].index(p)]))
            for j,tick in allobs:
                v=full(key,j) if p in clean else completed(n,q,b,j)
                u=acb(p)**(-points[j])
                y=v*(1-a[p]*u+(a[p]**2-a[p*p])*u*u)
                if not abs(y-acb(*tick)/10**24)<arb("1e-18"):
                    errors["wire"]+=1
        r,_=C.plan(row,True)
        baseline[(str(abs(m)),record_control(r,key))]+=1
        if abs(m)==36:
            alt=[n,q,b,-m]
            changed=gas[keys.index(alt)]
            hybrid=[x[:2]+y[2:] for x,y in zip(row,changed)]
            r,_=C.plan(hybrid)
            splice[record_control(r,key)]+=1
            gap=abs(rect(answers["answer"])-full(alt,4))
            if gap>0:
                counts["switched rejected"]+=1
            min_switch=min(min_switch,float(gap.lower()))
        if q==m==1:
            alt=[{1:11,11:14,14:15,15:1}[n],1,0,1]
            changed=gas[keys.index(alt)]
            r,_=C.plan([x[:2]+y[2:] for x,y in zip(row,changed)])
            other[record_control(r,key)]+=1
    return dict(counts=dict(counts),errors=dict(errors),diameters=widths,degrees=dict(deg),
                baseline=[[a,b,c] for (a,b),c in sorted(baseline.items())],center_splice=dict(splice),
                unrelated=dict(other),switch_gap=min_switch,max_right_residual=worst_right)


if __name__=="__main__":
    result=check()
    print(result)
    save("audit",result,"--check" in sys.argv)
