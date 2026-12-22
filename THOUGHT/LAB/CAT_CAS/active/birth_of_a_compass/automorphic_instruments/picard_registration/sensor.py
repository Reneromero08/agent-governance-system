"""Unpaired patches from quadratic twists. Modular reduction and independent all-residue check.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_twist").resolve()))
from ring import *
from reader import above,character
from itertools import product
from math import prod
from functools import reduce
ctx.prec=352

def generator(key):
    return reduce(mul,key,(1,0))

def draw():
    labels=[list(z) for row in [[769],[809],[9,73],[49,17],[17,41]]
            for z in product(*map(above,row))]
    need(len(labels)==12,"panel")
    if "--check" in sys.argv:
        key=get("key")
        need(sorted(key)==sorted(labels),"key")
    else:
        key=labels[:]
        SystemRandom().shuffle(key)
    record("key",key)
    return key

val,two=source.energy(0)
K=kernel(arb(get("odd")["center"]))

@lru_cache(None)
def radial_row(ys,k):
    y=arb(ys)
    rows=[]
    for m in range(1,k*k):
        ws=list(source.reps(m))
        if not ws:
            continue
        term=K(2*pi*arb(m).sqrt()*y)*y/2
        for w in ws:
            a,b=val(w)
            rows.append((int(w.real),int(w.imag),term*(two if m==2 else a+b)))
    return rows

def profile(y,k,key):
    need(y>3 and y<25,"height")
    # Round the small interval outward before caching.
    ys=y.str(64)
    need(arb(ys).contains(y),"cache box")
    co=[(i,j,t*prod(character(l,(i,j)) for l in key)) for i,j,t in radial_row(ys,k)]
    ratio=(arb(k+2)/(k+1))**4*(-6*y).exp()
    tail=3*y*(k+1)**4*10**46*(-6*k*y).exp()/(1-ratio)
    need(0<ratio<1,"tail")
    def wave(z):
        x=acb(0,2*pi*z.real).exp()
        w=acb(0,2*pi*z.imag).exp()
        a=[acb(1),x]
        b=[acb(1),w]
        for _ in range(2,k):
            a.append(a[-1]*x)
            b.append(b[-1]*w)
        return sum(t*((a[i]*b[j].conjugate()).real+(a[j]*b[i]).real) for i,j,t in co)
    return wave,tail

def reduce_at(z,y,steps):
    for q in steps:
        w=z-q
        d=w.real*w.real+w.imag*w.imag+y*y
        z,y=-w.conjugate()/d,y/d
    return z,y

def rise(z,y,l):
    # Reduce just the b=1 term, then undo translation v=-1.
    a=acb(*l)
    u,h=reduce_at(z+1/a,y,word((1,0),l))
    return u+1/a,h

@lru_cache(None)
def offsets(key):
    l=generator(key)
    data=[]
    for terms in product(*(field_data(p) for p in key)):
        b=(0,0)
        for i,(v,_,_) in enumerate(terms):
            a,c=mul(v,generator(key[:i]+key[i+1:]))
            b=(b[0]+a,b[1]+c)
        # Pick a short representative.
        x,y=mod(b,l)
        n=norm(l)
        a,c=mul((x,y),l)
        need(a%n==c%n==0,"residue")
        b=(a//n,c//n)
        data.append((acb(*b)/acb(*l),word(b,l),prod(t[2] for t in terms)))
    g=sum(t*acb(0,2*pi*w.real).exp() for w,_,t in data)
    need(g.imag.contains(0) and (g.real*g.real).contains(norm(l)) and not g.contains(0),"Gauss")
    return g.real,data

def literal(key,z,y,h,k):
    g,data=offsets(tuple(map(tuple,key)))
    base,fee=profile(h,k,[])
    total=arb(0)
    for w,steps,t in data:
        a,b=reduce_at(z+w,y,steps)
        need(h.overlaps(b) and abs(h-b)<arb("1e-62"),"height drift")
        total+=base(a)*t
    return total/g+arb(0,(len(data)*fee/abs(g)).upper())

def sample(key,y,s,indices,low=False,check=False):
    l=generator(key)
    points=[y*s*acb(0,2*pi*i/64).exp() for i in indices]
    pairs=[rise(z,y,l) if low else (z,y) for z in points]
    h=pairs[0][1]
    k=2 if h>=14 else 9
    f,fee=profile(h,k,key)
    out=[]
    for i,(z,b) in enumerate(pairs):
        need(b.overlaps(h) and abs(b-h)<arb("1e-70"),"circle")
        x=f(z)+arb(0,fee.upper())
        if i==0 and check:
            w=literal(key,points[0],y,h,k)
            need(w.overlaps(x),"independent translates")
            if k==9:
                x=w
        out.append(box(x*10**34))
    return out

def opening(key):
    def patch(y,low):
        return [sample(key,y,arb(j)/48,range(16 if j else 1),low,low and j==1) for j in range(5)]
    return dict(high=[patch(arb(i)/8,False) for i in range(120,193)],
                low=[patch(arb(1)/i,True) for i in [13500,15200]])

def upper(key):
    return [sample(key,arb(i)/4,arb(1)/8,range(16)) for i in [13,16,20,32]]

def reply(key,q):
    return sample(key,arb(str(q["y"])),arb(1)/8,[q["index"]],True,True)[0]

def withheld(key,q):
    return sample(key,arb(str(q["y"])),arb(1)/10,[i+arb(1)/3 for i in range(16)],True,True)

def run():
    stage=sys.argv[1]
    if stage=="open":
        key=draw()
        data=[opening(k) for k in key]
    else:
        key=get("key")
        if stage=="upper":
            data=[upper(k) for k in key]
        elif stage=="fresh":
            data=[sample(k,arb(15)/4,arb(1)/10,range(16)) for k in key]
        else:
            fn,tag={"reply":(reply,"ask"),"test":(withheld,"held")}[stage]
            data=[fn(k,q) for k,q in zip(key,get(tag),strict=True)]
    record("boxes_"+stage,data)
    def emit(z):
        if isinstance(z,dict):
            return {k:emit(v) for k,v in z.items()}
        if isinstance(z[0],int):
            return (z[0]+z[1])/(2*10**50)
        return [emit(v) for v in z]
    record(stage,emit(data))
    print(stage,len(data),flush=True)

if __name__=="__main__":
    run()
