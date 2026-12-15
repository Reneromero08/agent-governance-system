"""Check the entire analytic floor of the hyperbolic Dirichlet billiard.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard
"""
from fractions import Fraction as F
from flint import arb,acb,arb_poly,ctx

from frame257 import ball
from grade254 import load
from sample242 import seeds
from peel227 import save,mode,encoded,need

GRID=96
ORDER=56
UNIT=10**18
AB=[(a,b) for a in range(2,19) for b in range(1,a) if a*a+b*b<=324]
NS=[a*a+b*b for a,b in AB]


def upwards(x):
    return int(x.upper().ceil().unique_fmpz())


def down(x):
    return -upwards(-x)


def radial(m,r,c):
    # Local Taylor expansion of exp(pi*r/2) K_ir(q y). Cauchy bounds
    # the remainder on a disk of radius 1/4, independent of this recursion.
    q=2*arb.pi()*arb(m).sqrt()
    scale=(arb.pi()*r/2).exp()
    t=acb(q*c)
    f=t.bessel_k(acb(0,r))
    g=t.bessel_k(acb(1,r))
    need(f.imag.contains(0),"K real")
    u=[f.real*scale,-q*g.real*scale]
    for n in range(ORDER-2):
        z=((q*c)**2-r*r-n*n)*u[n]-(n+1)*(2*n+1)*c*u[n+1]
        if n>=1:
            z+=2*q*q*c*u[n-1]
        if n>=2:
            z+=q*q*u[n-2]
        u.append(z/(c*c*(n+1)*(n+2)))
    return arb_poly(u)


def floor(r,raw):
    grid=[(1+(arb.pi()*(2*k+1)/(2*GRID)).cos())/4 for k in range(GRID)]
    trig=[[(2*arb.pi()*a*u).sin() for a in range(19)] for u in grid]
    patches=[arb(j)/40 for j in range(29,40,2)]
    poly=[{m:radial(m,r,c) for m in set(NS)} for c in patches]
    peak=arb(0)
    sampled=0
    damaged=False
    # Center >= .725. |Re y| >= .475 throughout each complex disk.
    need((arb.pi()*r/2).exp()<10**22 and min(patches)-arb(1)/4>arb(47)/100,"Taylor domain")
    remainder=arb(10**22)*10/(9*10**ORDER)
    for i,x in enumerate(grid):
        for j in range(i):
            h=(1-x*x-grid[j]**2).sqrt()
            idx=min(range(len(patches)),key=lambda k:float(abs(h-patches[k])))
            z=h-patches[idx]
            need(abs(z)<=arb(1)/40,"Taylor radius")
            basis=poly[idx]
            value=arb(0)
            for c,m,(a,b) in zip(raw,NS,AB,strict=True):
                angular=trig[i][a]*trig[j][b]-trig[i][b]*trig[j][a]
                term=angular*basis[m](z)
                value+=c*term
                if m==10:
                    bad=term/10
            # Coefficient |c| <= 10, angular factor <= 2 and h <= 1.
            loss=20*(len(AB)+1)*remainder
            if abs((value+bad)*h)>loss+arb(1)/10000:
                damaged=True
            peak=peak.max(abs(h*value)+loss)
            sampled+=1
    need(sampled==GRID*(GRID-1)//2 and damaged,"Control never fired")
    # With one coordinate on the rho=3 Bernstein ellipse, the other
    # real, Re h > .55, |h| < 2, |Im x| <= 1/3. See STUDY270.
    M=10**26
    need(4*10*len(AB)*10**22 < M and 2*GRID < 14**2,"Envelope")
    residual=arb((1+14)**2*M)/3**(GRID-1)
    return peak,2*GRID*peak+residual


def check_wave(row,seed):
    ctx.prec,ctx.threads=256,1
    x=F(row["r"])
    need(row["seed"]==seed and 28<x<31 and abs(x-F(seed))<F(1,10**9),"Window")
    r=ball(x)
    cf=list(map(F,row["coefficients"]))
    need(len(cf)==len(AB) and cf[0]==1 and max(map(abs,cf))<=10,"Finite trial")
    # On the entire slab r <= 2*pi*sqrt(5)*y <= r+2.
    endpoint=acb(r+2).bessel_k(acb(0,r)).real*(arb.pi()*r/2).exp()
    need(endpoint>0 and 2*arb.pi()*arb(5).sqrt()<r,"Slab entirely above one")
    norm=endpoint*((1+2/r).log()/16).sqrt()
    sample,trace=floor(r,list(map(ball,cf)))
    fee=trace/2
    need(norm>fee,"Harmonic correction")
    lambda_error=(1+r*r)*fee/(norm-fee)
    # r^2 - (r-d)^2 >= 54 d here.
    delta=upwards(UNIT*lambda_error/54)+1
    offset=upwards(UNIT*abs(ball(x-F(seed))))
    good=delta+offset<UNIT//10**7
    return dict(seed=seed,r=row["r"],sample=upwards(sample*UNIT),wall=upwards(trace*UNIT),
                norm=down(norm*UNIT),lambda_error=upwards(lambda_error*UNIT),
                spectral_error=delta,offset=offset,inside=good,damaged_rejected=True)


def run():
    data=load("trial270.json")
    need(data["radius"]==18 and AB[:3]==[(2,1),(3,1),(3,2)],"Convention")
    rows=[]
    for t,s in zip(data["rows"],seeds()[:4],strict=True):
        rows.append(check_wave(t,s))
        print(rows[-1],flush=True)
    return dict(grid=GRID,unit=UNIT,taylor=ORDER,rows=rows)


if __name__=="__main__":
    save("wall270.json",encoded(run()),mode())
