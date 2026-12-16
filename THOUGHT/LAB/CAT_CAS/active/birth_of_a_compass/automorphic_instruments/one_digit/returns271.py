"""Exploratory choice of later returns from frequency geometry, before opening any wave row.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from flint import acb,arb,ctx
from fractions import Fraction as F
from arcs271 import SPATIAL,UNIT,basis,times,readings,enclosure
from grade254 import load
from frame257 import ball
from peel227 import need,mode,save,encoded


def schedule():
    # The same imaginary range as the 10,240-point Study 260 instrument.
    # New off-grid measurements. Minimize an interference proxy on radius 23.
    ts=times()
    modes=[a*a+b*b for a,b in SPATIAL]
    need(modes[:3]==[5,10,13],"Low modes")
    freq=[(arb(m)/5).log()/2 for m in modes]
    weights=[abs(v) for v in basis(SPATIAL,8,7,arb(0))]
    budget=ball(F(87*10239,100))
    def choose(j):
        step=ts[j+1]
        size=int((budget/step).floor().unique_fmpz())
        def loss(n):
            t=n*step
            den=weights[j]*(1-(freq[j]*t).cos())
            # |1-exp(ix)| = 2 |sin(x/2)|.
            return sum(2*arb(m).sqrt()*w*abs((z*t/2).sin())
                       for m,w,z in zip(modes[3:],weights[3:],freq[3:],strict=True))/den
        costs=[loss(n) for n in range(1,size+1)]
        first,second=sorted(range(size),key=lambda i:float(costs[i]))[:2]
        need(all(i==first or costs[first]<x for i,x in enumerate(costs)),"Unresolved geometry")
        return dict(n=first+1,size=size,time=enclosure((first+1)*step),
                    score=enclosure(costs[first]),runner=enclosure(costs[second]))
    return [choose(j) for j in (1,2)]


def run():
    ctx.prec,ctx.threads=192,1
    choices=schedule()
    t=times()
    at=[t[0],choices[0]["n"]*t[2],choices[1]["n"]*t[3]]
    terms=[basis(SPATIAL,8,7,q) for q in at]
    rows=[]
    for f in load("trials271.json")["rows"]:
        c=[ball(F(x)) for x in f["coefficients"]]
        rows.append(dict(id=f["id"],d=[enclosure(r) for r in readings(terms,c)]))
    return dict(choices=choices,unit=UNIT,rows=rows)


if __name__=="__main__":
    result=run()
    print(result["choices"])
    save("returns271.json",encoded(result),mode())
