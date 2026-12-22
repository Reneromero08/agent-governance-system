"""Anonymous high prime-power copies and a separate p-deleted spatial instrument.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles
"""
import sys,json
from pathlib import Path
from functools import cache
from itertools import combinations
from hashlib import sha256
from flint import arb,acb,ctx,arb_mat,acb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_concurrence"))
import compass as C
from observe import read,save,guard,need,signal
ctx.prec=212

import emit as E
from secrets import SystemRandom
from math import prod

T=[4,14,26,9,34]
families={2:((11,5,1),(1,13,-4)),3:((14,5,-1),(11,13,4)),5:((1,13,4),(14,13,-4))}


def panel():
    for p in families:
        for i,d in enumerate([6,10,11,12,13,14,15,16]):
            for sign in (-1,1):
                n=(d-1)//2+int(d%2==0 and sign==1)
                for alt in range(1+(n>5)):
                    yield [*families[p][i%2],p,d,sign,alt]


def point(p,index):
    if index<5:
        return acb(arb(1)/2,arb(T[index])/10)
    return acb(arb(1)/(2 if index<21 else 4),arb.pi()*(2*((index-5)%16)+1)/(32*arb(p).log()))


def polynomial(p,d,sign,alt,s):
    z=acb(p)**(arb(1)/2-s)
    r=d//2
    val=1+sign*z**d
    for j in range(1,r+1):
        x=arb((-1)**j*(1+j%5))/13
        if 2*j<d:
            val+=x*(z**j+sign*z**(d-j))
        elif sign>0:
            val+=x*z**j
    if alt:
        n=(d-1)//2+int(d%2==0 and sign>0)
        x=z+1/z
        g=prod(x-2*(arb(t)/10*arb(p).log()).cos() for t in T)
        h=(1+sign*z if d%2 else (1 if sign>0 else z-1/z))
        val+=z**r*h*g*x**(n-6)/8
    return val


@cache
def base(N,q,b,p,index):
    s=point(p,index)
    # Reuse the split integrator with a fresh cache key per new ordinate.
    if index<3:
        return E.value(N,q,b,index)
    E.S.append(s)
    return E.value(N,q,b,len(E.S)-1)


def ticks(v):
    raw=[int((x.mid()*10**24).floor().unique_fmpz()) for x in (v.real,v.imag)]
    need(abs(v-acb(*raw)/10**24)<arb("1e-18"),"input accuracy")
    return raw


def gas(key,mask,index):
    N,q,b,p,d,sign,alt=key
    a,_,_=E.arithmetic(N,q,b)
    s=point(p,index)
    u=acb(mask)**(-s)
    v=base(N,q,b,p,index)*(1-a[mask]*u+(a[mask]**2-a[mask*mask])*u*u)
    if p!=mask:
        v*=polynomial(p,d,sign,alt,s)
    return ticks(v)


@cache
def spatial(N,q,b,p,j):
    # Translate in the horizontal coordinate to remove multiples, no Euler input.
    z=acb(arb(137)/1000,arb(1)/32)*p**j
    chi=[acb(0)]*q
    for h in range(q-1):
        chi[pow(2,h,q)]=acb(0,-2*arb.pi()*b*h/(q-1)).exp()
    norm=sum(a*acb(0,2*arb.pi()*r/q).exp() for r,a in enumerate(chi))
    def wave(w):
        return sum(chi[r]*prod(((w+arb(r)/q)*d).modular_eta() for d in E.FACTORS[N])
                   for r in range(1,q))/norm
    y=wave(z)-sum(wave(z+arb(i)/p) for i in range(p))/p
    return ticks(y*z.imag**(len(E.FACTORS[N])//4))


def send(key,stage,r):
    if not r.get("ask"):
        return []
    p=r["p"]
    if stage=="space":
        # Gas inference and spatial choice are sealed by now.
        need(p==key[3],"spatial mask changed")
        return [spatial(*key[:3],p,j) for j in r["ask"]]
    return [[gas(key,p,j),gas(key,r["anchor"],j)] for j in r["ask"]]


if __name__=="__main__":
    stage=sys.argv[1]
    check="--check" in sys.argv
    if stage=="open" and not check:
        records=list(panel())
        SystemRandom().shuffle(records)
        save("keys",records,False)
    keys=read("keys")
    need(sorted(keys)==sorted(panel()),"roster")
    if stage=="open":
        save("commitment",{"keys":sha256(Path("keys.json").read_bytes()).hexdigest(),
                           "source":sha256(Path("source.py").read_bytes()).hexdigest()},check)
        save("opening",[[[gas(k,p,j) for j in range(3)] for p in C.P] for k in keys],check)
    else:
        payload=[send(k,stage,r) for k,r in zip(keys,read("ask_"+stage),strict=True)]
        save(stage,payload,check)
