"""Return from the independently reconstructed eigenwaves to the original partial lattice.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
from base import *
def join(key,m,info):
    d,h=key
    H=info["H"]
    n=4*(1<<H)
    def oriented_root():
        for y in range(1,isqrt(n//d)+1,2):
            x=isqrt(n-d*y*y)
            if x*x+d*y*y==n:
                # P=(2,omega). Its generator has (x-y)/2 even.
                z=C(x if (x-y)%4==0 else -x,y*R(d).sqrt())
                return (z/z.conjugate())**h
        raise ValueError("orientation")
    w=oriented_root()
    waves=[[R(x) for x in row] for row in m["waves"]]
    V=[]
    for row in waves:
        x=row[1]/2
        need(abs(x)<1,"nontrivial")
        y=(1-x*x).sqrt()
        chosen,=[v for v in [C(x,y),C(x,-y)] if (v**H).overlaps(w)]
        V.append(chosen)
    pred=[sum(a*x for a,x in zip(V,col))/len(V) for col in zip(*waves)]
    raw=[C(0) for _ in pred]
    for b in range(isqrt(8*len(raw)//d)+1):
        q=isqrt(8*len(raw)-d*b*b)
        for t in range(-q,q+1):
            if (t-b)%4 or (b==0 and t<=0):
                continue
            n=(t*t+d*b*b)//8
            z=C(t,R(d).sqrt()*b)
            raw[n-1]+=z**(2*h)/(8*n)**h
    need(all(z.overlaps(y) for z,y in zip(pred,raw)),"complex reconstruction")
    need(all(z.conjugate().real.overlaps(y.real) for z,y in zip(pred,raw)),"real ambiguity")
    split=[i+1 for i,(z,y) in enumerate(zip(pred,raw)) if not z.conjugate().overlaps(y)]
    need(2**(H-1)>len(raw) or 2**(H-1) in split,"dyadic orientation")
    return dict(D=d,n=len(raw),split=len(split),first=split[0],error=pack(max(abs(z-y).upper() for z,y in zip(pred,raw))))
rows=[join(*x) for x in zip(load("secret"),load("trace"),load("decision10")["laws"],strict=True)]
print("returned",sum(x["n"] for x in rows),"conjugate disagreements",sum(x["split"] for x in rows))
save("joined",rows)
