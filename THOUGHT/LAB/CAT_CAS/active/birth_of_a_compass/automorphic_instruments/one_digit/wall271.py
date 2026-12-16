"""Enclose the full Dirichlet floor as in Study 270, now through r=35.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from fractions import Fraction as F
from flint import arb,acb,ctx
from wall270 import GRID,ORDER,UNIT,AB,NS,radial,upwards,down
from frame257 import ball
from sample242 import seeds
from grade254 import load
from peel227 import save,mode,encoded,need


def floor(r,raw):
    grid=[(1+(arb.pi()*(2*k+1)/(2*GRID)).cos())/4 for k in range(GRID)]
    trig=[[(2*arb.pi()*a*u).sin() for a in range(19)] for u in grid]
    patches=[arb(j)/40 for j in range(29,40,2)]
    poly=[{m:radial(m,r,c) for m in set(NS)} for c in patches]
    peak=arb(0)
    sampled=0
    damaged=False
    # Center >= .725. |Re y| >= .475 throughout each complex disk.
    need((arb.pi()*r/2).exp()<10**25 and min(patches)-arb(1)/4>arb(47)/100,"Taylor domain")
    remainder=arb(10**25)*10/(9*10**ORDER)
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
    M=10**29
    need(4*10*len(AB)*10**25 < M and 2*GRID < 14**2,"Envelope")
    residual=arb((1+14)**2*M)/3**(GRID-1)
    return peak,2*GRID*peak+residual


def check_wave(row,seed):
    ctx.prec,ctx.threads=256,1
    x=F(row["r"])
    need(row["seed"]==seed and 28<x<35 and abs(x-F(seed))<F(1,10**9),"Window")
    r=ball(x)
    modes=[(a,b) for a in range(2,24) for b in range(1,a) if a*a+b*b<=23**2]
    cf=[F(c) for c,(a,b) in zip(row["coefficients"],modes,strict=True) if a*a+b*b<=18**2]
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
    data=load("trials271.json")
    need(data["radius"]==23 and len(data["rows"])==72,"Inputs")
    rows=[]
    for t,s in zip(data["rows"][:8],seeds()[4:12],strict=True):
        rows.append(check_wave(t,s))
        print(rows[-1],flush=True)
    return dict(grid=GRID,unit=UNIT,taylor=ORDER,rows=rows)


if __name__=="__main__":
    save("wall271.json",encoded(run()),mode())
