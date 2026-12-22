"""Compute two reflection systems. Fork a restricted reader per erasure.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
"""
from common import *
from flint import arb_poly
import os
from functools import lru_cache

def radial(r):
    need(64<r<65,"r")
    scale=(pi*r/2).exp()
    @lru_cache(None)
    def expansion(j):
        u=acb(j)
        c=[u.bessel_k(acb(0,r)).real*scale,-u.bessel_k(acb(1,r)).real*scale]
        for k in range(159):
            a=(j*j-r*r-k*k)*c[k]-j*(k+1)*(2*k+1)*c[k+1]
            if k:
                a+=2*j*c[k-1]
            if k>1:
                a+=c[k-2]
            c.append(a/(j*j*(k+1)*(k+2)))
        terms=[]
        for m in (2,10,30,55,75,90,110,125):
            a=arb(m)/100
            v=(j-arb(".51"))*a.sin()
            terms.append(((66*a-v).exp()*(a*(pi/(2*v)).sqrt()+1/v)).upper())
        return arb_poly(c),ball(min(terms)/10**10+arb("1e-47"))
    def K(x):
        need(x>4,"argument")
        if x>155:
            return ball(10**46*(-x).exp())
        j=round(float(x))
        need(abs(x-j)<arb(".51"),"range")
        p,e=expansion(j)
        return p(x-j)+e
    for m in [5,40,64,71,104,138]:
        x=arb(m)+arb(".49")
        need(K(x).overlaps(acb(x).bessel_k(acb(0,r)).real*scale),"Taylor check")
    return K

def tail(y):
    a=arb("1.01")
    t=2*pi*y*a.sin()
    first=20000*28**3*y*(66*a-27*t).exp()*(pi/(54*t)).sqrt()
    ratio=(arb(29)/28)**3*(-t).exp()
    need(ratio<1,"ratio")
    return first/(1-ratio)

def modes(o):
    return [(x,y) for x in range(1,28) for y in range(o,x+1-o) if x*x+y*y<=729]

def geometry(r):
    K=radial(r)
    q={norm(a):2*pi*arb(norm(a)).sqrt() for a in modes(0)}
    @lru_cache(None)
    def radial_row(j,h):
        y=arb(h)/100
        if j>=0:
            y/=y*y+arb(j)/46**2
        return {m:y*K(y*t) for m,t in q.items()},tail(y)
    @lru_cache(None)
    def trig(i,j,h):
        angle=2*pi*i/46
        if j>=0:
            angle/=(arb(h)/100)**2+arb(j)/46**2
        return [[(k*angle).cos() for k in range(28)],[(k*angle).sin() for k in range(28)]]
    grid=[(i,j,h) for h in (70,73) for i in range(24) for j in range(i+1)]
    def row(o,i,j,h):
        l=i*i+j*j
        a,e=radial_row(-1,h)
        b,f=radial_row(l,h)
        p,t=trig(i,-1,h)[o],trig(j,-1,h)[o]
        u,v=trig(i,l,h)[o],trig(j,l,h)[o]
        s=1-2*o
        vals=[]
        for x,y in co[o]:
            m=x*x+y*y
            w=a[m]*(p[x]*t[y]+s*p[y]*t[x])-s*b[m]*(u[x]*v[y]+s*u[y]*v[x])
            vals.append(w if 0<y<x else w/2)
        return vals+[ball(e+f)]
    co=[modes(0),modes(1)]
    return [[row(o,*g) for g in grid] for o in range(2)]

def fit(o,d,rows):
    m=modes(o)
    missing=[a for a in m if a not in d]
    idx=[m.index(a) for a in missing]
    M=arb_mat([[row[j] for j in idx] for row in rows])
    known=arb_mat([[d.get(a,0)] for a in m]+[[1]])
    rhs=-(arb_mat(rows)*known)
    T=M.mid().transpose()
    G=T*M.mid()
    for i in range(len(idx)):
        G[i,i]+=arb("1e-32")
    P=G.solve(T).mid()
    E=-(P*M)
    for i in range(len(idx)):
        E[i,i]+=1
    z=P*rhs
    b=[ball(10000*arb(norm(a)).sqrt()) for a in missing]
    for _ in range(4):
        y=z+E*arb_mat([[x] for x in b])
        b=[x.intersection(y[j,0]) for j,x in enumerate(b)]
    return [[*a,*box(x)] for a,x in zip(missing,b) if norm(a)<=484]

def read(n,i,grids):
    out=f"free{i}_{n}"
    protect(["mask"+str(n)],out)
    data=loadmask(n,i)
    record(out,[fit(o,d,grids[o]) for o,d in enumerate(data)])

if __name__=="__main__":
    for i,center in enumerate(get("centers")):
        grids=geometry(arb(center))
        for n in masks:
            child=os.fork()
            if not child:
                read(n,i,grids)
                os._exit(0)
            need(os.waitpid(child,0)[1]==0,"reader")
        print("spatial reconstruction",i,flush=True)
