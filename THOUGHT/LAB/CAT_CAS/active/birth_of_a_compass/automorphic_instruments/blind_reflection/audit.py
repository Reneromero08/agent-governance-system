"""Grade sealed predictions by full theta integrals and direct spatial q series.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
"""
from collections import Counter
from functools import cache
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import sys
import emit,infer,reader
from observe import need,save,read
from flint import arb,acb,ctx

ctx.prec=248
PI=2*arb.pi()
Q=10**13
N=88


def interval(t):
    return arb(t[0]).union(arb(t[1]))/Q


def box(t):
    return acb(*map(interval,t))


def exact_weights(row):
    k,line,d,sign,dense=row
    out={}
    for n in range(1,d+1):
        if d%n:
            continue
        h=min(n,d//n)
        num=7 if h==1 else (0 if not dense else
            (1+sign if h*h==d else (-1)**h*(1+h%5)))
        out[n]=arb(num)*(sign if n>h else 1)/7
    return out


def point(p,j,d):
    if j<3:
        return arb("0.4")+PI*j/arb(p).log()
    if j<5:
        return arb(85 if j==3 else 140)/100
    return (2*j-9)*PI/(4*arb(d).log())


def integral(k,line,s):
    # Split at 5/4, not at either constructor's height.
    r=arb(k-1)/2
    a=emit.basis(k,line)
    def half(x,h):
        c=PI*h
        z=sum(a[n]*acb(c*n).gamma_upper(x+r)/acb(c/h*n)**x for n in range(1,N+1))
        n=N+1
        ratio=(arb(n+1)/n)**(k//2+1)*(-c).exp()
        need(c*n>k and ratio<1 and 0<x.real<1,"tail")
        tail=2*n*(c*n)**(k//2)*(-c*n).exp()/(1-ratio)
        e=arb(0,tail.upper())
        return z+acb(e,e)
    return (half(s,arb(5)/4)+(-1)**(k//2)*half(1-s,arb(4)/5))*acb(PI)**s/(s+r).gamma()


@cache
def erased(k,line,p,j,d):
    s=acb(arb("0.5"),point(p,j,d))
    u=acb(p)**(-s)
    return integral(k,line,s)*(1-emit.basis(k,line)[p]*u+u*u)


def spatial(k,line,d,weights):
    z=acb(arb(19)/100,1)/arb(d).sqrt()
    a=emit.basis(k,line)
    def evaluate(v):
        inverse=v.imag<arb("0.75")
        u=-1/v if inverse else v
        need(u.imag>arb("0.70"),"spatial height")
        q=(acb(0,PI)*u).exp()
        val=sum(a[n]*arb(n).sqrt()*n**(k//2-1)*q**n for n in range(1,N+1))
        n=N+1
        rat=(arb(n+1)/n)**(k//2+1)*abs(q)
        need(rat<1,"spatial tail")
        tail=n**(k//2+1)*abs(q)**n/(1-rat)
        err=arb(0,tail.upper())
        return (val+acb(err,err))/(v**k if inverse else 1)
    return sum(c*(h*z.imag)**(k//2)*evaluate(h*z) for h,c in weights.items())


def audit():
    need(sha256(Path("predictions.json").read_bytes()).hexdigest()=="2749b91c706004a2d353d81f83b9e2cdc58faa66258c5331f798c7645ca0e0b3","unsealed")
    keys=read("keys")
    need(len(keys)==60 and sorted(keys)==sorted(emit.roster()),"roster")
    data=read("transcript")
    stats=Counter()
    maxerr=Counter()
    masks=Counter()
    paths=Counter()
    examples=[]
    misses=[]
    for key,tape,law,extra,local,angles,result in zip(keys,data["clocks"],data["laws"],read("extra"),
            read("local"),read("angles"),read("predictions"),strict=True):
        k,line,d,sign,dense=key
        truth=exact_weights(key)
        p=law["clean"]
        masks[p]+=1
        paths[tuple(q for q,_ in tape)]+=1
        eta=(-1)**(k//2)*sign
        need(law["law"]==[k,d] and d%p and local["eta"]==eta,"law")
        a=emit.basis(k,line)
        need(all(abs(a[n]-infer.coeff(k,local["i"],n))<arb("1e-50") for n in range(1,81)),"basis")
        need(interval(local["linear"]).contains(-a[p]) and interval(local["determinant"]).contains(1),"local")
        need(not interval(local["linear"]).contains(-emit.basis(k,-line)[p]),"sibling")
        weight_bad=False
        def check(q,j,tick):
            t=point(q,j,d)
            mult=sum(v*acb(h)**acb(0,-t) for h,v in truth.items() if h%q)
            s=erased(k,line,q,j,d if j>=5 else 1)*mult
            need(abs(s-acb(*tick)/10**24)<arb("1e-18"),"masked integral")
            stats["gas"]+=1
        for q,values in tape:
            for j,tick in enumerate(values):
                check(q,j,tick)
        for j,tick in enumerate(extra,3):
            check(p,j,tick)
        for j,tick in enumerate(angles,5):
            check(p,j,tick)
        stats["angle"]+=len(angles)
        votes=[tuple(v) for q,v,n in law["history"] if v and v!=[0,0]]
        need(votes,"no votes")
        stats["first_vote_correct"]+=int(votes[0]==(k,d))
        repeats=[v for j,v in enumerate(votes) if v in votes[:j]]
        stats["first_agreement_"+("none" if not repeats else "correct" if repeats[0]==(k,d) else "wrong")]+=1
        counts=Counter(votes)
        winners=[v for v in counts if counts[v]==max(counts.values())]
        stats["plurality_"+("tie" if len(winners)>1 else "correct" if winners[0]==(k,d) else "wrong")]+=1
        if not dense and d in (210,420):
            ref=keys.index([k,line,1,1,0])
            need(tape[:4]==data["clocks"][ref][:4] and votes[:4]==[(k,1)]*4,"zero information")
            stats["false_consensus"]+=1
            if k==28 and line==1 and sign==1:
                examples.append([d,law["history"]])
        for q,v,_ in law["history"]:
            need(not d%q or v==[k,d],"clean label")
            stats["nonreturn"]+=int(v==[0,0])
            stats["abstain"]+=int(v is None)
        found={h:interval(v) for h,*v in result["weights"]}
        # Odd reflection suppresses the central coordinate, so it is implicit.
        for h in truth.keys()-found.keys():
            need(h*h==d and sign==-1 and truth[h]==0,"omission")
            found[h]=arb(0)
        need(found.keys()==truth.keys(),"divisors")
        for h,x in found.items():
            need(x.contains(truth[h]),"weight")
            maxerr["weight"]=max(maxerr["weight"],float(abs(x-truth[h]).upper()))
            weight_bad |= not (abs(x-truth[h])<arb("1e-8"))
            stats["weights"]+=1
        stats["weight_failed"]+=int(weight_bad)
        s=acb(arb("0.37"),arb("1.91"))
        def full(u):
            return integral(k,line,u)*sum(v*acb(h)**(arb(1)/2-u) for h,v in truth.items())
        def G(u):
            return (acb(arb(d).sqrt()/PI)**u)*(u+arb(k-1)/2).gamma()
        lhs=full(s)
        rhs=full(1-s)*G(1-s)/G(s)
        need(abs(lhs-eta*rhs)<arb("1e-45") and abs(lhs+eta*rhs)>arb("1e-6"),"sign")
        wave=spatial(k,line,d,truth)
        for name,y,unit in [("full",lhs,arb(1)),("spatial",wave,max(arb(1),abs(wave)))]:
            z=box(result[name])
            need(z.contains(y),"predicted box "+name)
            err=abs(z-y)/unit
            maxerr[name]=max(maxerr[name],float(err.upper()))
            if not err<arb("1e-7"):
                stats[name+"_failed"]+=1
                misses.append([key,name,float(err.upper()),float(abs(z.mid()-y).upper())])
        stats["graded"]+=1
    need(stats["false_consensus"]==16,"precision or control")
    return dict(misses=misses,stats=dict(stats),worst=dict(maxerr),paths=[[list(a),b] for a,b in paths.items()],
                clean=sorted(map(list,masks.items())),examples=examples,fixed=reader.abstract())


if __name__=="__main__":
    check=sys.argv[1:]==["--check"]
    need(check or not sys.argv[1:],"args")
    result=audit()
    print(result,flush=True)
    save("results",result,check)
