"""Second raw signal calculation and decoder audit with mpmath.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction
from functools import lru_cache
from math import isqrt
from pathlib import Path
import json
import sys
import mpmath as m

m.mp.dps=75
HERE=Path(__file__).resolve().parent
D,N=65536,96


def load(n):
    return json.loads((HERE/(n+".json")).read_text())


def check(x):
    if not x:
        raise ArithmeticError("independent test failed")


def catalogue():
    return sorted(d for q in range(1,65664) if
                  65409 <= (d:=q if q%4==3 else 4*q) <= 65663 and
                  all(q%(p*p) for p in range(2,isqrt(q)+1)))


@lru_cache(None)
def form_rows(d):
    forms=[]
    for a in range(1,isqrt(d//3)+1):
        for c in range(a,(d+a*a)//(4*a)+1):
            if 4*a*c < d:
                continue
            b=isqrt(4*a*c-d)
            if b<=a and b*b==4*a*c-d:
                forms.append((a,b,c))
    return sorted(forms)


@lru_cache(None)
def lattice(f):
    a,b,c=f
    out=[0]*(N+1)
    lim=isqrt(2*N)
    for x in range(-lim,lim+1):
        for y in range(-lim,lim+1):
            n=a*x*x+b*x*y+c*y*y
            if 0<n<=N:
                out[n]+=1
    check(all(v%2==0 for v in out))
    return [v//2 for v in out[1:]]


def verify():
    plan,key=load("schedule"),load("key")
    left,right,answers=map(load,("left","right","answers"))
    inv=load("inverse")
    fields=catalogue()
    check(fields==plan["fields"] and len(inv)==len(fields))
    rows,ys=[],[[] for _ in left]
    worst=0
    for ix,j in enumerate(plan["sites"]):
        t=2*m.pi*D*j/255
        s=m.mpc('28.5',t)
        q=m.gamma(s)**2*m.sin(m.pi*s)/m.pi
        gains={d:q*(m.sqrt(d)/(2*m.pi))**(2*s-1) for d in key["panel"]+[D]}
        r=[(m.mpf(d)/D)**28*m.expj(t*m.log1p(m.mpf(d-D)/D)) for d in fields]
        rows.extend(([m.re(x) for x in r],[m.im(x) for x in r]))
        powers=[m.exp(-s*m.log(n)) for n in range(1,N+1)]
        for i,meta in enumerate(key["labels"]):
            a,b=0,0
            for d,k,word in meta["terms"]:
                fs=form_rows(d)
                diff=[u-v for u,v in zip(lattice(fs[0]),lattice(fs[k]))]
                w=Fraction(word)
                val=m.fdot(powers,diff)*w.numerator/w.denominator
                a+=val*gains[d]
                b+=val
            for tape,value in ((left,a),(right,b)):
                level,re,im=tape[i][ix]
                measured=m.mpc(re,im)*m.power(2,level-32)
                err=abs(measured-value)*m.power(2,32)/max(1,abs(value))
                check(err<1)
                worst=max(worst,err)
                if tape is left:
                    x=measured/gains[D]
                    ys[i].extend((m.re(x),m.im(x)))
    unit=2**140
    mat=[[int(m.nint(x*unit)) for x in row] for row in rows]
    maxerr=0
    bound=plan["path"][-1]["bound_e15"]
    for i,line in enumerate(inv):
        res=max(abs(sum(v*w for v,w in zip(line,col))-int(i==k)*unit*2**48)
                for k,col in enumerate(zip(*mat)))
        residual=m.mpf(res+sum(map(abs,line)))/unit/2**48
        maxerr=max(maxerr,residual)
        gain=m.mpf(sum(map(abs,line)))/2**48
        sigma=m.mpf('28.5')
        tail=2**(1-sigma)*(1+2/(sigma-2))
        error=(m.mpf(65663)/65536)**28*(tail+2**-32*(1+tail))
        check((residual+gain*error+2**-44)*10**15 <= bound)
        for vec,expected in zip(ys,answers):
            check(int(m.nint(m.fdot(line,vec)/16))==expected[i])
    return dict(raw_verified=2*len(left)*len(plan["sites"]),outputs=len(fields)*len(left),
                sites=len(plan["sites"]),max_fraction_sensor_budget=m.nstr(worst,10),
                inverse_residual=m.nstr(maxerr,10),independent_prefix=N)


if __name__=="__main__":
    result=verify()
    if sys.argv[1:]==["--record"]:
        with (HERE/"independent.json").open("x") as out:
            out.write(json.dumps(result,indent=2)+"\n")
    elif sys.argv[1:]!=["--check"] or load("independent")!=result:
        raise ValueError("receipt mismatch")
    print(result)
