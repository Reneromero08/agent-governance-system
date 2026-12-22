"""Grade against additive Gauss characters and independent local products.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
"""
from sign import *
from reader import addresses,above
from euler import missed
from itertools import combinations
from collections import Counter
ctx.prec=256

@lru_cache(None)
def measure(l,z):
    val=gauss(l)(z,0)
    chi=val.unique_fmpz()
    need(chi is not None and abs(chi)<=1,"translation")
    return int(chi)

def gas(l,primes):
    y=acb(1)
    for p in primes:
        c=base()(p)
        z=measure(l,p)*(acb(-7,-3)*arb(norm(p)).log()/2).exp()
        y/=1-c*z+z*z
    e=arb(0,(abs(y)*missed()).upper())
    return y+acb(e,e)

def fixed(labels,primes):
    pairs=sorted(set(l for l in labels if 0<l[0]<l[1]))
    legal=[z for z in primes if norm(z) not in {norm(l) for l in labels}]
    sets={z:{l for l in pairs if compare(l,z)!=compare(l[::-1],z) and compare(l,z) and compare(l[::-1],z)}
          for z in legal}
    score=lambda z:len(sets[z])
    best=max(legal,key=score)
    ans={}
    for k in range(1,len(pairs)+1):
        fit=next((c for c in combinations(legal,k) if set.union(*(sets[z] for z in c))==set(pairs)),None)
        if fit:
            ans=dict(count=k,first=fit)
            break
    need(ans,"no fixed solution")
    return dict(above5=score((1,2)),best=best,pairs=score(best),menu=ans,
                full=[z for z in legal if score(z)==len(pairs)])

def grade():
    key=list(map(tuple,get("secret")))
    primes=list(map(tuple,addresses(484)))
    need(len(primes)==93,"prime panel")
    forecast=get("forecast")
    packets=get("opening")
    classes={}
    rows=[]
    for l,p,q,d,v in zip(key,packets,get("questions"),get("decisions"),forecast["rows"],strict=True):
        classes.setdefault(str(p),[]).append(l)
        x,X=p[0]
        y,Y=p[1]
        n=norm(l)
        # Stronger check: only one integer, without imposing prime or parity.
        unique=(n-1)**320<1<<(y-X)<=n**320<=1<<(Y-x)<(n+1)**320
        target=gas(l,primes)
        actual=[measure(l,z) for z in primes]
        zeros=[z for z,a in zip(primes,actual) if not a]
        need(zeros==[l],"bad factor")
        hit=bool(v and unrect(v["prediction"]).overlaps(target))
        alt=None if not v or not v["conjugate"] else unrect(v["conjugate"]).overlaps(target)
        rows.append(dict(norm=n,unique=unique,choice=d["choice"]==list(l),asked=q["ask"],
                         signs=sum(a==b for a,b in zip(actual,d.get("signs",[]))),
                         zero=zeros[0],gas=rect(target),hit=hit,mirror=alt,
                         plain=unrect(forecast["base"]).overlaps(target)))
    need(all(len(v)==len(above(norm(v[0]))) and len({norm(k) for k in v})==1 for v in classes.values()),"alias count")
    return dict(classes=len(classes),one_guess_max=len(classes),rows=rows,fixed=fixed(key,primes))

if __name__=="__main__":
    ans=grade()
    print(ans["classes"],ans["fixed"])
    for k in ["unique","choice","signs","hit","mirror","plain"]:
        print(k,Counter(v[k] for v in ans["rows"]))
    record("grade",json.loads(json.dumps(ans)))
