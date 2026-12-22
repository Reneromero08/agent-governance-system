"""The sender reads spatial tables and returns direct shells on demand.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
"""
from codec import *

from secrets import SystemRandom
from functools import cache
tables=[("../picard_transport/odd","../picard_pair/even"),
        ("../picard_mixture/odd","../picard_mixture/second"),("odd","cosine")]
def allowed(m):
    return m%2 and all(m%t for t in forbidden)
def table(file,ok):
    d=get(file)
    return {(x,y):arb(l).union(arb(h))/d["scale"] for x,y,l,h in d["rows"] if ok(x*x+y*y)}

def build(extra=()):
    used=set()
    def ok(m):
        return allowed(m) or m in extra
    data=[(table(w,ok),table(c,ok)) for w,c in tables]
    def parts(i,z):
        x,y=int(z.real),int(z.imag)
        m=x*x+y*y
        need(z==complex(x,y) and ok(m),"source leak")
        used.add(m)
        W,C=data[i]
        h=max(abs(x),abs(y)),min(abs(x),abs(y))
        t=x*y*(abs(x)-abs(y))
        return C[h],W[h]*(1 if t>0 else -1) if t else arb(0)
    d=[]
    for i in range(3):
        a=bases[17]
        c,w=parts(i,a)
        t=parts(i,17)[0]
        v=(1+parts(i,a*a)[0]-t)/2
        need(v>0 and not w.contains(0) and v.overlaps(c*c-t),"anchor")
        d.append(v.sqrt()/abs(w))
    def trace(j,z):
        i=j//2
        c,w=parts(i,z)
        return c+(-1)**j*d[i]*w
    @cache
    def shell(j,n,m):
        total=acb(0)
        for x in range(1,isqrt(m)+1):
            y=isqrt(m-x*x)
            if y*y+x*x==m:
                total+=acb(x,-y)**n*trace(j,complex(x,y))
        return total/m**(n//2)
    return used,trace,shell

def draw():
    if "--check" in sys.argv:
        keys=get("keys")
    else:
        rng=SystemRandom()
        sets=[list(a) for k in (3,4) for a in it.combinations(range(6),k)]
        rng.shuffle(sets)
        keys=[[a,rng.sample(range(4,11),len(a)),angles[i%6]] for i,a in enumerate(sets)]
        rng.shuffle(keys)
    need(sorted(a for a,w,n in keys)==sorted(list(a) for k in (3,4) for a in it.combinations(range(6),k)),"sets")
    for a,w,n in keys:
        need(len(set(w))==len(w)==len(a) and min(w)>=4 and max(w)<=10 and n in angles,"key")
    record("keys",keys)
    return keys

def aggregate(key,shell,*args):
    a,w,n=key
    total=acb(0)
    for j,l in zip(a,w):
        b=acb(l)
        for t in args:
            b*=shell(j,n,t)
        total+=b
    return total/sum(w)

if __name__=="__main__":
    if sys.argv[1]=="open":
        used,_,shell=build()
        packet=[[rect(aggregate(key,shell,*uvr)) for uvr in it.product(U,V,R)] for key in draw()]
        need(used==set(U+V+R+[289]),"opening norms")
        record("packet",packet)
        record("access",sorted(used))
    else:
        answers=[]
        for key,q in zip(get("keys"),get("requests"),strict=True):
            p=q["ask"]
            need(p in choices,"question")
            used,_,shell=build([p*p])
            answers.append(rect(aggregate(key,shell,p*p)))
            need(used=={17,289,p*p},"reply norms")
        record("answers",answers)
