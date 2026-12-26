"""Source. Index-prime geometric sublattices followed by a similarity.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from base import *
from random import SystemRandom


def forms(d):
    return [(a,b,(d+b*b)//(4*a)) for a in range(1,isqrt(d//3)+1)
            for b in range(1,a+1,2) if (d+b*b)%(4*a)==0 and (d+b*b)//(4*a)>=a]


def reduced(a,b,c):
    while True:
        t=(a-b)//(2*a)
        c+=b*t+a*t*t
        b+=2*a*t
        if a<=c:
            return a,abs(b),c
        a,c=c,a


@lru_cache(None)
def roots(d,p):
    return tuple(j for j in range(p) if (j*j+d)%p==0)


def links(f,index,p):
    a,b,c=f
    if p==2:
        slopes=[j for j in range(2) if (a*j*j+b*j+c)%2==0]
    elif a%p:
        t=pow(2*a,-1,p)
        slopes=[(j-b)*t%p for j in roots(4*a*c-b*b,p)]
    else:
        slopes=[-c*pow(b,-1,p)%p] if b%p else []
    out=[]
    if not a%p:
        out.append(index[reduced(a//p,b,c*p)])
    for j in slopes:
        n=a*j*j+b*j+c
        need(n%p==0,"slope")
        out.append(index[reduced(n//p,2*a*j+b,a*p)])
    return sorted(out)


def setup():
    rng=SystemRandom()
    prior=[v["d"] for v in load("../local_global/audit")["groups"]]+[4027]
    if "--check" in sys.argv:
        data=load("secret")
        ds=[r[0] for r in data]
        new=set(ds)-set(prior)
        need(len(ds)==18 and len(new)==3 and set(prior)<=set(ds) and
             all(12000<d<13000 and d%4==3 and prime(d) for d in new),"selection")
    else:
        ds=prior+rng.sample([i for i in range(12003,13000,4) if prime(i)],3)
        rng.shuffle(ds)
        data=[]
        for d in ds:
            F=forms(d)
            rng.shuffle(F)
            b=BANK[:]
            rng.shuffle(b)
            data.append([d,[list(f) for f in F],b])
    bank=[]
    for d,F,b in data:
        F=list(map(tuple,F))
        need(sorted(F)==forms(d) and sorted(b)==BANK,"archive")
        index={f:i for i,f in enumerate(F)}
        bank.append([[links(f,index,p) for f in F] for p in b])
    save("secret",data)
    save("blind",bank)


def reveal():
    need(Path("basis.sha256").exists(),"basis not sealed")
    out=[]
    for d,F,b in load("secret"):
        F=list(map(tuple,F))
        index={f:i for i,f in enumerate(F)}
        j=next(i for i,f in enumerate(F) if f[0]!=1)
        out.append(dict(bank=b,port=j,rows=[links(F[j],index,p) for p in P if p>97]))
    save("access",out)


if __name__=="__main__":
    if sys.argv[1]=="initial":
        setup()
    else:
        reveal()
