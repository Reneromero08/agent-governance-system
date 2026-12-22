"""Separate full theta and Euler-factor reconstruction. Audit every pairing.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access
"""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
from itertools import product,combinations
from math import isqrt
import json,sys
from flint import arb,acb,ctx


def need(cond,why):
    if not cond:
        raise ValueError(why)


def load(name,pin=None):
    raw=Path(name+".json").read_bytes()
    if pin:
        need(sha256(raw).hexdigest()==pin,name)
    return json.loads(raw)


def disk(pair):
    return arb(pair[0]).union(arb(pair[1]))/10**13


def time(p,k):
    if k in (0,1,2):
        return arb("0.4")+2*k*arb.pi()/arb(p).log()
    return arb({3:"0.85",4:"1.4",5:"1.91"}[k])


def wave(p,t):
    return acb(p)**acb(0,-t)


def packet(z):
    return acb(z[0],z[1])/10**24


@lru_cache(None)
def theta(d,r,n):
    # All principal ideals of norm n, by shells, one sign only.
    total=arb(0)
    for b in range(1+isqrt(4*n//d)):
        m=4*n-d*b*b
        a=isqrt(m)
        if a*a!=m or (a-b*(d%2))%2:
            continue
        total+=(1 if not b or not a else 2)*(acb(a,b*arb(d).sqrt())**(2*r)).real/(4*n)**r
    return total


@lru_cache(None)
def base(d,r,p,k):
    t=time(p,k)
    s=acb(arb(1)/2,t)
    c=2*arb.pi()/arb(d).sqrt()
    # Full unmasked completion via the undilated lattice.
    v=acb(0)
    for n in range(1,121):
        a=theta(d,r,n)
        if a!=0:
            v+=a*(acb(c*n)**(-s))*acb(c*n).gamma_upper(s+r)
    ratio=arb(122)**(1+r)/121**(1+r)*(-c).exp()
    x=c*121
    need(c>1 and ratio<1 and x>2*r,"independent tail")
    rem=4*121*x**r*(-x).exp()/(1-ratio)
    return acb(2*v.real+arb(0,rem.upper()))*(acb(c)**s)/(s+r).gamma()


def strip(n,p):
    k=0
    while n%p==0:
        k+=1
        n//=p
    return n,k


def uniform_separation(p):
    table=[]
    for r in range(13):
        g=[acb(arb(r)+arb(1)/2,time(p,j)).gamma() for j in range(3)]
        a=g[0]*g[2]/g[1]**2
        table.append(a/a.conjugate())
    least=min(abs(a-b).lower() for a,b in combinations(table,2))
    need(least>0,"shift separation")
    return float(least)


def audit():
    keys=load("key","0048a7d62f3f87b53036227391cb471944ad1ea4cf3bf69f56c0e51bb3d789ab")
    need(sorted(map(tuple,keys))==list(product((7,8,11),(1,3),(-1,0,1),(-1,0,1))),"coverage")
    guesses=load("common","c52572e44a60ddb990f7a2dbe3af20952fed82b22f934c77a2788cae3cb0c754")
    fit=load("factors","32f2cf745e020523c26936cbee6630d42cc096652e07e029d6a60c0bf16502e8")
    sets={p:load("laws"+str(p)) for p in (3,5)}
    data={p:[a+b+c for a,b,c in zip(*(load(prefix+str(p)) for prefix in
                   ("clock","local","hold")),strict=True)] for p in sets}
    need(all(len(v)==54 for v in [guesses,fit,*sets.values(),*data.values()]),"lengths")
    checked=phase_ok=sign_ok=ties=0
    nearest=arb(1000)
    largest=arb(0)
    diameter=0
    identity={}
    small={3:0,5:0}
    for i,(d,r,u,v) in enumerate(keys):
        sig={3:u,5:v}
        scale=d*(3 if u else 1)*(5 if v else 1)
        law=[r,scale]
        need(all(guesses[i][k]==[law] for k in ("first","repeat","both")),"scale and shift")
        f=fit[i]
        need([f["r"],f["d"]]==law and f["copy"]==[u,v] and f["base_sign"]==1,"copies")
        need(f["sign"]==(u or 1)*(v or 1) and f["prior"]==1+int(bool(u*v)),"sign")
        ties+=int(f["prior"]>1)
        sign_ok+=1
        for idx,p in enumerate((3,5)):
            q=15//p
            vals=data[p][i]
            need(len(vals)==6,"held-out size")
            e=strip(scale,p)[0]
            expected=[]
            z=e
            while z<=10**6:
                expected.append([r,z])
                z*=p
            need(all(sets[p][i][k]==expected for k in ("first","repeat","both")),"complete orbit")
            small[p]+=int(e==scale)
            other=strip(sets[q][i]["first"][0][1],p)[1]
            need(e*p**other==scale,"exponent exchange")
            eta,a,b=f["factors"][idx]
            need(eta==(sig[q] or 1),"remaining sign")
            a0=-theta(d,r,p)
            b0=a0*a0-theta(d,r,p*p)
            need(disk(a).contains(a0) and disk(b).contains(b0),"local coefficients")
            diameter=max(diameter,a[1]-a[0],b[1]-b[0])
            for k,z in enumerate(vals):
                t=time(p,k)
                zp=wave(p,t)
                x=zp/arb(p).sqrt()
                surviving=1+sig[q]*wave(q,t)
                val=base(d,r,p,k)*surviving
                true=val*(1+a0*x+b0*x*x)
                need(abs(packet(z)-true)<arb("1e-18"),"point enclosure")
                checked+=1
                nearest=min(nearest,abs(true).lower())
                if k==5:
                    noise=arb(0,arb("1e-18").upper())
                    measured=packet(z)+acb(noise,noise)
                    den=1+disk(a)*x+disk(b)*x*x
                    # Predict phase before using measured magnitude.
                    g=acb(arb(r)+arb(1)/2,t).gamma()*acb(2*arb.pi())**acb(0,-t)
                    pred=eta*wave(e,t)*den/den.conjugate()*g.conjugate()/g
                    need((pred-measured/measured.conjugate()).contains(0),"held-out phase")
                    reconstructed=measured*(1+sig[p]*zp)/den
                    full=val*(1+sig[p]*zp)
                    need(reconstructed.contains(full),"held-out amplitude transfer")
                    largest=max(largest,abs(reconstructed-full).upper())
                    phase_ok+=1
        identity[tuple(str(data[p][i]) for p in (3,5))]=i
    need(len(identity)==54 and diameter<3*10**11,"identity and widths")
    counts=dict(rejected=0,matched=0,different=0,third_world=0)
    for i,j in product(range(54),repeat=2):
        a,b=sets[3][i]["first"],sets[5][j]["first"]
        shared=[x for x in a if x in b]
        if keys[i][:2]!=keys[j][:2]:
            need(not shared,"different bases")
            counts["rejected"]+=1
        else:
            k=identity[str(data[3][i]),str(data[5][j])]
            need(shared==guesses[k]["first"],"crossed source")
            if i==j:
                counts["matched"]+=1
            else:
                counts["different"]+=int(shared!=guesses[i]["first"])
                counts["third_world"]+=int(k not in (i,j))
    return dict(scale=len(guesses),sign=sign_ok,point_disks=checked,holdout=phase_ok,
                ties=ties,min_abs=float(nearest),max_hold_error=float(largest),
                max_width=diameter/10**13,minimum={str(p):v for p,v in small.items()},cross=counts,
                distinct={str(p):len(set(map(str,data[p]))) for p in data},
                shift_separation={str(p):uniform_separation(p) for p in sets})


if __name__=="__main__":
    ctx.prec=288
    report=audit()
    if sys.argv[1:]==["--check"]:
        need(report==load("audit"),"audit drift")
    else:
        need(not sys.argv[1:],"args")
        with Path("audit.json").open("x") as f:
            f.write(json.dumps(report,indent=1)+"\n")
    print(report)
