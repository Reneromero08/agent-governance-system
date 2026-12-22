"""Uniform bounds and independent direct checks before ratios.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains
"""
from base import *
def rem(m,p):
    return arb(2)/m**p*(1+arb(m)/(p-1))
def costs(k,r):
    h=H(k,r+ball("1e-10")).lower()
    need(h>0,"gamma")
    b=2*pi*(arb(3)/5).cos()
    strip=(pi*factorial(k-1)*factorial(k-2)/2).sqrt()/b**k
    trap=4*10**46*strip/((2*pi*3*64/5).exp()-1)
    a=2*pi*(arb(1)/5).sin()
    u=Y[0]
    v=Y[-1]
    lo=3*256*16*24*(pi/(2*a)).sqrt()*(arb(66)/5).exp()*(u+1/a)**5
    lo*=u**(k-arb(11)/2)/(k-arb(11)/2)
    hi=3*256*16*10**46*v**(k-arb(1)/2)*(-2*pi*v).exp()
    hi/=((1-arb(16)*(-2*pi*v).exp())*(2*pi*v-k))
    noise=1028*sum(y**(k-1) for y in Y)/64
    # A single corner pixel is already enough in the coarse setting.
    fail=v**(k-1)/(9*64*10**16*H(k,r+ball("1e-10")).upper())
    return [x/h for x in [lo,hi,trap,noise/10**96]],fail
def read(i):
    rows=get("grid"+str(i))
    need(len(rows)==161 and all(len(z)==9 for z in rows),"grid")
    return [[sum(dft(row,mask)*y**(k-1) for row,y in zip(rows,Y))/(64*10**96)
             for mask in masks] for k in range(82,105,2)]
def compute():
    err=[0]*4
    failure=[]
    residual=[]
    for i,rr in enumerate(centers()):
        r=arb(rr)
        m=read(i)
        f=paths[i]
        C=table(f)
        for k,(axis,diag) in zip(range(82,105,2),m):
            e,floor=costs(k,r)
            err=[max(u,ceil(v*10**48)) for u,v in zip(err,e)]
            failure.append(int(floor.lower().floor().unique_fmpz()))
            # Independent Mellin integral of the prefix via arithmetic.
            for flag,z in enumerate([axis,diag],1):
                a=arb(0)
                for n in range(1,16):
                    for w in reps(n):
                        x,y=int(w.real),int(w.imag)
                        if (x%3!=0)+(y%3!=0)==flag:
                            a+=C[max(x,y),min(x,y)].mid()/n**(k//2)
                dif=abs(z/H(k,r)-a)
                residual.append(ceil(dif*10**48))
                need(dif<sum(e),"Mellin check")
    raw=arb(sum(err))/10**48
    need(raw<arb("1e-20"),"mesh")
    need(min(failure)>1,"noise control")
    need(2*rem(4,39)+raw<arb("1e-19"),"aliases")
    need(rem(2,39)+raw<arb("4e-12"),"relative")
    need(2**49*(rem(5,39)+raw)<arb("1e-9"),"diagonal")
    return dict(scale=48,low_high_strip_noise=err,coarse_corner_min=min(failure),
                checks=len(residual),largest_residual=max(residual))
if __name__=="__main__":
    a=compute()
    print(a)
    record("budget",a)
