"""Emit complex raw values. Give the decoder only the left tape.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: immutable schedule, elementary norm counts, functional equation.
VERIFICATION INPUTS: none. Right control and class labels are separate.
"""
from design import D,S,PI,EPS,C,R,HERE,site,load,save,require
from fractions import Fraction as Q
from functools import lru_cache
from random import Random
import sys
sys.path.insert(0,str(HERE.parent/"conductor"))
from bank import forms,prime,count,mass

N=64
REM=R(N)**(2-S)/(S-2)


def challenges(fields):
    allowed = [d for d in fields if prime(d) and d%4==3 and forms(d)[-1][0]>2]
    require(len(allowed)>=3,"no prime panel")
    lo,mid,hi=allowed[0],allowed[len(allowed)//2],allowed[-1]
    a=Q(hi**28-mid**28,hi**28-lo**28)
    blend=[(lo,-1,a),(hi,-1,1-a)]
    tests=[("single",[(d,-1,Q(1))]) for d in (lo,mid,hi)]
    tests.extend([("balanced",blend),("near",[(mid,-1,Q(4095,4096))]+
                  [(d,i,w/4096) for d,i,w in blend]),
                  ("same",[(mid,-1,Q(1,2)),(mid,1,Q(1,2))])])
    Random(140255).shuffle(tests)
    return dict(panel=[lo,mid,hi],allowed=allowed,labels=[
        dict(case=name,terms=[[d,i,str(w)] for d,i,w in parts]) for name,parts in tests])


@lru_cache(None)
def coefficients(d,i):
    fs=forms(d)
    require(sum(map(mass,fs))%2==1 and fs[1]!=fs[-1],"class promise")
    return [count(fs[0],n)-count(fs[i],n) for n in range(1,N+1)]


def weight(word):
    q=Q(word)
    return R(q.numerator)/q.denominator


def encode(z,tail):
    mag=abs(z)
    level=max(0,int((mag.log()/R(2).log()).mid().floor().unique_fmpz()))
    step=R(2)**(level-32)
    a,b=(int((u/step+R(1)/2).floor().unique_fmpz()) for u in (z.real,z.imag))
    require(abs(C(a,b)*step-z)+tail < EPS*max(R(1),(mag-tail).lower()),"raw sensor")
    return [level,a,b]


def generate(schedule,key):
    left,right=[[] for _ in key["labels"]],[[] for _ in key["labels"]]
    for j in schedule["sites"]:
        s=site(j)
        powers=[C(n)**(-s) for n in range(1,N+1)]
        factor={d:(C(d)/(4*PI**2))**(s-R(1)/2)*s.gamma()/(1-s).gamma()
                for d in key["panel"]}
        for ix,case in enumerate(key["labels"]):
            raw,ordinary,err=C(0),C(0),R(0)
            for d,i,w in case["terms"]:
                b=weight(w)*sum(x*a for x,a in zip(powers,coefficients(d,i)))
                raw+=factor[d]*b
                ordinary+=b
                err+=weight(w)*abs(factor[d])*REM
            left[ix].append(encode(raw,err))
            right[ix].append(encode(ordinary,REM))
    return left,right


if __name__=="__main__":
    schedule=load("schedule")
    key=challenges(schedule["fields"])
    left,right=generate(schedule,key)
    save("left",left)
    save("right",right)
    save("key",key)
    print(len(left),"anonymous traces of",len(left[0]),"raw complex values")
