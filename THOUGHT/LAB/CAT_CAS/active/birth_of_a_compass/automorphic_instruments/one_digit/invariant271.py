"""Sufficient precision for a whole coefficient class, independent of catalogue IDs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from flint import arb,ctx
from fractions import Fraction as F
from field271 import ball,MODES,gas_tail,angle,down,TICK
from arcs271 import times
from grade254 import load
from peel227 import need,mode,encoded,save

R=75
W=F(1,50)
U=10**70


def run():
    ctx.prec,ctx.threads=320,1
    # Check only the size assumptions. The signs are absent from the bound.
    rows=load("tight271.json")["rows"]
    base=load("field271.json")["rows"]
    for t,b in zip(rows,base,strict=True):
        need(t["seed"]==b["seed"] and b["ratio"]<=R,"Unpaid sup")
        for key in ("mode10","mode13"):
            a,z=t[key]
            need(max(a,-z)>=TICK*W,"Small target")
    d=angle((2,1),8)[1]
    def factor(v):
        return abs(ball(angle(v,8)[1]/d))
    def size(v,s):
        a,b=v
        return factor(v)*(arb(5)/(a*a+b*b))**(arb(s)/2)
    def cap(v):
        a,b=v
        return R*arb(a*a+b*b).sqrt()/2
    tail7=R*gas_tail(8,7)+sum(cap(z)*size(z,7) for z in MODES[3:])
    need(MODES[:3]==[(2,1),(3,1),(3,2)],"Order")
    def margin(j,s):
        v=MODES[j]
        m=sum(x*x for x in v)
        other=MODES[3-j]
        B=cap(other)*size(other,s)
        X=cap(v)*size(v,s)
        L=ball(W)*size(v,s)
        f=tail7*(arb(5)/17)**(arb(s-7)/2)
        q=1-(times()[j+1]*(arb(m)/5).log()/2).cos()
        # The paired squared magnitudes have main term 2*A*x*q.
        cost=4*(1+B+X)*f+2*f*f
        gap=2*(1-B)*L*q-cost
        if 1>B+X+f and gap>0:
            return down(U*gap/(4*(1+B+X+f)**2))
        return 0
    start=[]
    for j in (1,2):
        s=next(s for s in range(7,161) if margin(j,s)>0)
        start.append(s)
    s=max(start)
    return dict(unit=U,ratio=R,min_coefficient=[W.numerator,W.denominator],
                first_sufficient=start,common=s,strict_per_log=[margin(j,s) for j in (1,2)])


if __name__=="__main__":
    result=run()
    print(result)
    save("invariant271.json",encoded(result),mode())
