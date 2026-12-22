"""Retrospective rank completion from a split prime and its square.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
"""
from codec import *

import read
from itertools import product

def finer():
    near=(arb(26)/25).log()/8
    far=arb(2).log()/8
    # Near 10, 20 or 25 the non-target integer is at least five.
    # Sum from five upwards <= sqrt(2)/4.
    return arb(2)/10**9+3/(N*far.sin())**8+arb(2).sqrt()/4/(N*near.sin())**8

def enclose(data,q,w):
    # Keep the original window and the same point tape.
    read.targets=[10,20,25]
    read.leakage=finer
    return read.extract(data,q,w)

def cut(a):
    l,h=a.lower(),a.upper()
    return [(l+(h-l)*j/32).union(l+(h-l)*(j+1)/32) for j in range(32)]

def sq(a):
    return abs(a)**2

def prove(row,extra):
    x,y,z,t=[unrect(q).real for q in row["shells"][1:5]]
    a=unrect(row["shells"][5])
    b,c,d=extra
    v=1+y-x*x
    e=x+z-x*y
    g=1+y+t-y*y-e*e/v
    need(v>0 and g>0,"rank three")
    B=b-x*a
    C=c-y*a-e*B/v
    P=sq(a.real)+sq(B.real)/v
    Q=sq(a.imag)+sq(B.imag)/v
    T=a.real*a.imag+B.real*B.imag/v
    cuts={}
    for n in range(4,25,4):
        phase=acb(2,-1)**n/5**(n//2)
        u,s=sq(phase.real),sq(phase.imag)
        need(u>0 and s>0 and (u+s).contains(1),"phase")
        cuts[n]=(u,s,1-1/(4*u),1/(4*s)-1,2*(s-u))
    alive={n:0 for n in cuts}
    minerr={n:None for n in cuts}
    for G,X,Y in product(cut(g),cut(C.real),cut(C.imag)):
        p=P+sq(X)/G
        q=Q+sq(Y)/G
        cross=abs(2*(T+X*Y/G)-d.imag)
        for n,(u,s,alpha,beta,offset) in cuts.items():
            if p/u+q/s>arb(144)/5:
                continue
            err=cross.max(abs(alpha*p+beta*q+offset-d.real))
            lb=max(0,read.lower(err))
            if lb==0:
                alive[n]+=1
            minerr[n]=lb if minerr[n] is None else min(minerr[n],lb)
    return dict(orders=[n for n,count in alive.items() if count],
                viable=list(alive.values()),error=list(minerr.values()),
                extra=list(map(rect,extra)),base=[box(p) for p in (v,g,P,Q,T)],residual=rect(C))

if __name__=="__main__":
    protect(["gas","floors"],"split")
    packet=get("gas")
    w=read.window()
    answers=[]
    for j,row in enumerate(get("floors")["rows"]):
        if row["floor"]==3:
            extra=enclose(packet["values"][j],arb(packet["radius"])/Z,w)
            answers.append(dict(index=j,**prove(row,extra)))
    print(answers)
    record("split",dict(leak=up(finer()),answers=answers))
