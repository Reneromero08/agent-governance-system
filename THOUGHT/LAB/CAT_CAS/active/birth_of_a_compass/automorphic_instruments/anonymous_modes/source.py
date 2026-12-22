"""Generate actual modular twists and transfer banks. No imports into the learner.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
"""
import random
from math import prod
from itertools import islice,count
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../prime_return").resolve()))
from base import *

axes=[[(271,9)],[(271,3),(277,3)],[(401,25)],[(311,5),(331,5)],
      [(271,27)],[(271,9),(277,3)],[(271,3),(277,3),(283,3)]]
aux=list(islice((675*i+1 for i in count(2,2) if prime(675*i+1)),64))
P=[p for p in range(2,200) if prime(p)]
need(len(P)==46,"primes")


def root(q):
    factors=[f for f in range(2,q) if (q-1)%f==0 and prime(f)]
    return next(a for a in range(2,q) if all(pow(a,(q-1)//f,q)!=1 for f in factors))


@lru_cache(None)
def residues(q,m):
    need(prime(q) and (q-1)%m==0,"bad modulus")
    z=pow(root(q),(q-1)//m,q)
    u={pow(z,j,q):j for j in range(m)}
    return {p:u[pow(p,(q-1)//m,q)] for p in P}


def tau():
    t=[0,1]
    sigma=[sum(j for j in range(1,n+1) if n%j==0) for n in range(200)]
    for n in range(1,199):
        x=-24*sum(sigma[j]*t[n+1-j] for j in range(1,n+1))
        need(x%n==0,"integral")
        t.append(x//n)
    return t


def round14(x):
    return int((x*10**14+R(1)/2).floor().unique_fmpz())


def build():
    rng=random.Random(863874)
    t=tau()
    records=[]
    for spec in axes:
        states=list(product(*(range(m) for q,m in spec)))
        rng.shuffle(states)
        rows=[]
        for p in P:
            a=t[p]/R(p**11).sqrt()
            sign=prod(1 if pow(p,(q-1)//2,q)==1 else -1 for q in aux+[q for q,m in spec])
            def value(x):
                w=R(residues(263,262)[p])/262
                for j,(q,m) in zip(x,spec):
                    w+=R(j*residues(q,m)[p])/m
                return round14(a*sign*(w*2*R.pi()).cos())
            rows.append([value(x) for x in states])
        records.append(dict(spec=[list(a) for a in spec],states=[list(x) for x in states],data=rows))
    ref=load("../prime_return/trace")+[load("../prime_return/odd_reference")["matrix"]]
    keys=load("../prime_return/secret")+[[4027,1]]
    for table,key in zip(ref,keys,strict=True):
        waves=table["waves"]
        perm=rng.sample(range(len(waves)),len(waves))
        records.append(dict(old=key,ids=perm,
                            data=[[round14(R(waves[i][p-1])) for i in perm] for p in P]))
    rng.shuffle(records)
    for b in records:
        for label,pool in [("cal",[p for p in P if p<=43]),("target",[p for p in P if p>43])]:
            b[label]=rng.sample(pool,len(pool))
    save("sealed",dict(aux=aux,roots={str(q):root(q) for q in sorted(set(aux+[263]+[q for a in axes for q,m in a]))},
                       primes=P,banks=records))


def deliver(stage):
    banks=load("sealed")["banks"]
    def rank(xs):
        labels=sorted(set(xs),reverse=True)
        return [labels.index(x) for x in xs]
    if stage=="ranks":
        save(stage,[dict(cols=[rank(b["data"][P.index(p)]) for p in b["cal"]]) for b in banks])
    elif stage=="initial":
        save(stage,[[[b["data"][P.index(p)][j] for j in law["first"]] for p in b["target"]]
                    for b,law in zip(banks,load("laws"),strict=True)])
    elif stage=="extra":
        save(stage,[[None if q["next"] is None else b["data"][P.index(p)][q["next"]]
                     for p,q in zip(b["target"],qs,strict=True)]
                    for b,qs in zip(banks,load("questions"),strict=True)])
    else:
        raise ValueError(stage)


if __name__=="__main__":
    if sys.argv[1]=="build":
        build()
    else:
        deliver(sys.argv[1])
