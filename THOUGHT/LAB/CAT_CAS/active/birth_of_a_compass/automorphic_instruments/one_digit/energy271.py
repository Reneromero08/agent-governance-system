"""Price shared shell energy when estimating late contrasts of an infinite wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from math import isqrt
from fractions import Fraction as F
from flint import acb,arb,ctx
from arcs271 import times,basis,angle
from field271 import M,LOW,MODES,TICK,up,down,Q,D,W,ball
from tight271 import tighten,chord
from grade254 import load
from peel227 import need,save,mode,encoded

BANDS=[[j for j,m in enumerate(M) if m>196 and isqrt(m)==h] for h in range(14,37)]


def prepare():
    # Low coordinate rows as in the first proof. Add two later returns,
    # the reference and the original order-eight norm-13 comparison.
    rows=[[Q*int(i==j) for j in range(len(M))] for i in LOW]
    from spatial269 import fixed
    p,q=load("returns271.json")["choices"]
    t=times()
    for u in (t[0],p["n"]*t[2],q["n"]*t[3],t[3]):
        z=basis(MODES,8,7,u)
        rows.extend([[fixed(x.real) for x in z],[fixed(x.imag) for x in z]])
    return rows


def energy_bound(seed,strong):
    # At one height per shell, all the retained radial weights are
    # simultaneously bounded away from zero. Pay both derivatives.
    r=ball(F(seed))
    start=r-(arb(7)/2 if strong else 2)
    low=27 if strong else 28
    factor=arb(14)/25 if strong else arb(4)/5
    need(start>low and start/14<arb(12)/5,"Uniform slab")
    a=arb(1)/10
    v=low*a.sin()
    dx=(35*a-v).exp()*(arb.pi()/(2*(v-1))).sqrt()
    dr=(35*a-v).exp()*(a*(arb.pi()/(2*v)).sqrt()+1/v)
    for j in range(120):
        x=start+arb(2*j+1)/100
        z=acb(x).bessel_k(acb(0,r)).real*(arb.pi()*r/2).exp()
        lower=(x-arb(1)/100)*(z-dx/100-dr/D)
        need(factor*lower>2*arb.pi()*arb(2).sqrt(),"Shell energy")
    # Sum h^(-11/2), starting at h=36. Include the full cutoff shell.
    d=abs(ball(angle((2,1),8)[1]))
    return (factor*arb(5)**(arb(7)/2)/d*(2+arb(1)/36).sqrt()*
            2/(9*arb(35)**(arb(9)/2)))


def enclose(seed,R,caps,ends,c,rad,strong):
    tail=R*energy_bound(seed,strong)
    budget=(14*R*Q//25) if strong else (4*R*Q//5)
    C=W*Q**2
    def cover(i):
        lo,hi=[],[]
        for E,fees in ends:
            t=E[i]
            m=sum(t[j]*c[j] for j in LOW)
            z=sum(abs(t[j])*rad[j] for j in LOW)+fees[i]*Q+R*sum(caps)*W*Q
            for band in BANDS:
                q=sum(M[j]*t[j]**2 for j in band)
                u=isqrt(q)
                z+=min(sum(abs(t[j])*rad[j] for j in band),
                       (u+int(u*u<q))*budget)
            lo.append((m-z)//C)
            hi.append(-(-(m+z)//C))
        return min(lo),max(hi)
    def disk(i):
        a,b=cover(i)
        u,v=cover(i+1)
        mid=abs(acb(a+b,u+v))/(2*Q)
        fee=abs(acb(b-a,v-u))/(2*Q)+tail
        need(mid>fee,"Zero")
        return mid-fee,mid+fee
    (a,b),*other=[disk(len(LOW)+2*j) for j in range(4)]
    return dict(seed=seed,tail=up(tail*TICK),
                bounds=[[down(TICK*(a/d).log()),up(TICK*(b/h).log())] for h,d in other])


def run():
    need(sorted(LOW+sum(BANDS,[]))==list(range(len(M))) and Q%5==0,"Shell cover")
    geo=chord()
    rows=prepare()
    out=[]
    def both(*args):
        return tuple(enclose(*args,choice) for choice in (False,True))
    for t in load("field271.json")["rows"]:
        x=tighten(geo,rows,t,both)
        print(x[1],flush=True)
        out.append(x)
    return [dict(unit=TICK,rows=list(vals)) for vals in zip(*out,strict=True)]


if __name__=="__main__":
    create=mode()
    first,second=run()
    save("energy271.json",encoded(first),False)
    save("shell271.json",encoded(second),create)
