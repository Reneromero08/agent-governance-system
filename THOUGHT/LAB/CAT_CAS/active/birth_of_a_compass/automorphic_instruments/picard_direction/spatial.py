"""One masked spatial observation per process. No hidden coefficients.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
"""
from base import *
angles=[(arb(x)/100,(arb(x)/100).sin()) for x in (2,8,25,48,70,90,110,135)]
def radial(r):
    need(64<r<65,"center")
    scale=(pi*r/2).exp()
    def K(x):
        if x>155:
            return ball(arb(10**46)*(-x).exp())
        f=acb(x).bessel_k(acb(0,r))
        need(f.imag.contains(0),"real kernel")
        errors=[]
        for a,s in angles:
            v=x*s
            errors.append(((66*a-v).exp()*(a*(pi/(2*v)).sqrt()+1/v)).upper())
        return f.real*scale+ball(min(errors)/10**10)
    return K
def tail(y):
    a,s=angles[-2]
    t=2*pi*y*s
    first=3*23**8*y**5*(66*a-22*t).exp()*(pi/(44*t)).sqrt()
    ratio=(arb(24)/23)**8*(-t).exp()
    need(ratio<1 and y>arb(".85"),"tail")
    return noise(first/(1-ratio))
def series(r,groups,heights):
    K=radial(r)
    L=[(2*pi*arb(m).sqrt(),v) for m,v in groups.items()]
    for y in heights:
        x=sum((K(q*y)*v for q,v in L),acb(0))
        yield y**5*x+tail(y)
def measure(row,a):
    groups={}
    seen=set()
    for x,y,l,h in row["rows"]:
        need(not divides(a,(x,y)) and (x,y) not in seen,"mask")
        seen.add((x,y))
        m=x*x+y*y
        groups[m]=groups.get(m,acb(0))+acb(x,-y)**4*unpack((l,h))
    need(seen=={(x,y) for x in range(1,23) for y in range(23)
                if x*x+y*y<=484 and not divides(a,(x,y))},"support")
    k,t=mesh(norm(a))
    start=-int((arb(".16")/t).floor().unique_fmpz())
    end=ceil(4/t)
    values=series(arb(row["center"]),groups,[(j*t).exp() for j in range(start,end+1)])
    return dict(start=start,end=end,samples=[rect(z) for z in values])
if __name__=="__main__":
    j=int(sys.argv[1])
    name="mask"+str(j)
    out="high"+str(j)
    protect([name],out)
    result=[measure(row,ideals[j]) for row in get(name)]
    record(out,result)
    print(j,sum(len(r["samples"]) for r in result),flush=True)
