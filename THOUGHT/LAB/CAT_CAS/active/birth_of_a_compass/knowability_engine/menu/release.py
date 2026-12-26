"""Generate anonymous raw t measurements independently of the Fourier calibration.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: prime fields, spatial equations and the sealed site list.
VERIFICATION INPUTS: no estimator decisions or calibration columns used as signal.
"""
from fractions import Fraction as Q
from random import Random
import sys
from common import HERE,check,read,pin,save,panels,labels,U,E
from independent import C,R,P,grid,theta,walk
sys.path.insert(0,str(HERE.parent/"companion"))
from derive import directions


def orbit(d):
    fs=grid(d)
    chain=[fs[0]]
    while len(chain)<len(fs):
        pool=set(directions(chain[-1])[0])-set(chain)
        if len(pool)!=1:
            return None
        chain.append(pool.pop())
    h=2*len(fs)-1
    def lift(i):
        return chain[min(i%h,(-i)%h)]
    for i,f in enumerate(chain):
        check(sorted(directions(f)[0])==sorted([lift(i-1),lift(i+1)]),"class cycle")
    return [-2*(2*P*chain.index(f)/h).cos() for f in fs[1:]]


def trials(tag,ds,columns):
    r=len(columns)
    jobs=[]
    for name,i in zip(["first","second","third"],ds):
        jobs.append((name,{next(j for j,x in enumerate(columns) if x[0]==i):Q(1)}))
    a=max(j for j,x in enumerate(columns) if x[0]==ds[0])
    jobs.append(("last",{a:Q(1)}))
    jobs.append(("tiny",{0:Q(4095,4096),a+1:Q(1,4096)}))
    jobs.append(("dense",{i:Q(2*(i+1),r*(r+1)) for i in range(r)}))
    signals=[]
    for name,recipe in jobs:
        check(sum(recipe.values())==1,"normalized")
        masses=[sum((recipe.get(j,Q(0)) for j,x in enumerate(columns) if x[0]==d),Q()) for d in ds]
        weights=[R(w.numerator)/w.denominator for j in range(r) for w in [recipe.get(j,Q())]]
        signals.append((name,weights,list(map(str,masses))))
    if tag!="walk":
        signed=orbit(ds[0])
        check(signed and min(signed)<0 and abs(sum(signed)-1)<R(2)**-170,"signed character")
        signals.append(("character",signed+[R(0)]*(r-len(signed)),["1","0","0"]))
    Random(161601+r).shuffle(signals)
    return signals


def digit(v):
    k=int((v.mid()*U+R(1)/2).floor().unique_fmpz())
    check(abs(v*U-k)<R(2)/3,"transmission rounding")
    return k


def make(tag,ds,plan):
    lab=labels(tag,ds)
    m=len(lab)//2+2
    cases=trials(tag,ds,lab)
    real=[dict(clean=[],stress=[]) for _ in cases]
    costs=0
    for pos,j in enumerate(plan["sites"]):
        block=[]
        radius=R(0)
        for d in ds:
            if tag=="walk":
                block.extend(walk(d,j+1,m))
            else:
                values,rem,n=theta(d,j+1,m)
                costs+=n
                radius=max(rem,radius)
                block.extend(values)
        check(len(block)==len(lab),"signal dimension")
        # One allowed perturbation aligned with the first component's decoder.
        x,y=plan["forms"][0][1+2*pos:3+2*pos]
        a=C(x,y)
        direction=a/abs(a) if x or y else C(1)
        for buf,(_,z,_) in zip(real,cases):
            eps=sum(abs(v) for v in z)*radius
            signal=sum(v*w for v,w in zip(z,block))+C(R(0,eps),R(0,eps))
            v=signal+direction*(R(99)/(100*E))*max(R(1),abs(signal).lower())
            for mode,value in (("clean",signal),("stress",v)):
                pair=[digit(value.real),digit(value.imag)]
                diff=abs(C(*pair)/U-signal)
                check(diff*E<=max(R(1),abs(signal).lower()),"actual disk")
                buf[mode].extend(pair)
    meta=[dict(case=n,mass=y) for n,_,y in cases]
    print(tag,len(cases),"packets at",len(plan["sites"]),"sites,",costs,"gamma pairs",flush=True)
    return real,dict(labels=meta,gamma_pairs=costs)


if __name__=="__main__":
    filters=read("filters")
    reply,key={},{}
    for tag,ds in panels():
        reply[tag],key[tag]=make(tag,ds,filters["panels"][tag]["plan"])
    save("observed",dict(panels=reply,filters=pin("filters")))
    save("truth",dict(panels=key,observed=pin("observed")))
