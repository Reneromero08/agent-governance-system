"""Enclose normalized rows using two endpoint matrices and their common spectral drift.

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
import numpy as np
from flint import acb,arb,ctx,fmpz_mat
from field271 import (LOW,M,W,TICK,Q,D,up,down,ball,setup,matrix,targets,
                      global_bound,shells,gas_tail,PROBES)
from grade254 import load
from peel227 import need,encoded,save,mode


def drift():
    # Additional change of the basis, from a true parameter to the center,
    # on the whole fundamental domain. The upper envelope decreases in y.
    y=1/arb(2).sqrt()
    total=0
    for i in LOW:
        m=arb(M[i]).sqrt()
        candidates=[]
        for j in (6,10,20,30,50,70,90,100,120,140):
            a=arb(j)/100
            v=2*arb.pi()*y*m*a.sin()
            need(v>arb(1)/2,"Decreasing Gaussian bound")
            bound=m*y*(35*a-v).exp()*(a*(arb.pi()/(2*v)).sqrt()+1/v)
            candidates.append(up(bound*TICK))
        total+=min(candidates)
    return (total+D-1)//D


def energy(seed):
    # Each of modes 5 and 13 alone contributes its coefficient squared
    # times this lower bound, since the whole vertical torus is present.
    r=ball(F(seed))
    need(r-4>2*arb.pi()*arb(13).sqrt() and r-4>24,"Slabs above one")
    a=arb(1)/10
    v=24*a.sin()
    dx=(35*a-v).exp()*(arb.pi()/(2*(v-1))).sqrt()
    dr=(35*a-v).exp()*(a*(arb.pi()/(2*v)).sqrt()+1/v)
    need(v>1,"Bound on shifted cosh")
    error=dx/200+dr/D
    scale=(arb.pi()*r/2).exp()
    order=acb(0,r)
    s=arb(0)
    for j in range(800):
        x=r-4+arb(2*j+1)/200
        z=acb(x).bessel_k(order).real*scale
        lo=(abs(z)-error).max(arb(0))
        s+=lo**2/(x+arb(1)/200)
    return s/1600


def chord():
    # The K interpolation error never exceeds four kernel ticks.
    caps,g=setup()
    a=arb(1)/20
    v=2*arb.pi()*arb(5).sqrt()*arb(35)/100*a.sin()
    bound=(35*a-v).exp()*((a*a+1/v)*(arb.pi()/(2*v)).sqrt()+2*a/v)
    need(bound*Q/(2*D**2)<4,"K curvature")
    def price(side):
        xs,points=side
        def charge(row):
            return 4*D*sum((abs(x)+1)*c for x,c in zip(row,caps,strict=True))
        return xs,[(x,charge(x)) for x,_ in points]
    return caps,[(price(a0),price(a1)) for a0,a1 in g]


def tighten(geo,rows,base,extension=None):
    seed=base["seed"]
    R=base["ratio"]
    ends=[matrix(geo,F(seed)+F(s,D)) for s in (-1,1)]
    v=sum(np.asarray(a,dtype=float)[:,1:] for a,b in ends)/(2*Q**2)
    rhs=np.asarray(rows,dtype=float)[:,1:].T/Q
    dual=v@np.linalg.solve(v.T@v+9e-14*np.eye(v.shape[1]),rhs)
    need(np.isfinite(dual).all() and np.max(abs(dual))*W<2**60,"Dual range")
    weights=np.rint(dual.T*W).astype(np.int64).tolist()
    # For W_21=1, write (b-w A)W at the two endpoints. Use the
    # same weights throughout. Chord and rounding fees are in 'fees'.
    C=W*Q**2
    def residual(A,fees):
        exact=(fmpz_mat(weights)*fmpz_mat(A)).tolist()
        err=[[x*W*Q-int(y) for x,y in zip(row,r,strict=True)]
             for row,r in zip(rows,exact,strict=True)]
        cost=[sum(abs(x)*e for x,e in zip(w,fees,strict=True))*R*Q
              for w in weights]
        return err,cost
    bounds=[residual(a,b) for a,b in ends]
    c=[0]*len(M)
    rad=[a*R for a in geo[0]]
    c[0],rad[0]=Q,0
    # Centers and radii in Q ticks of the normalized coefficients.
    def cover(i):
        lo,hi=[],[]
        for E,fees in bounds:
            t=E[i]
            m=sum(x*y for x,y in zip(t,c,strict=True))
            z=sum(abs(x)*y for x,y in zip(t,rad,strict=True))+fees[i]*Q
            if i>=len(LOW):
                z+=R*sum(geo[0])*W*Q   # one target tick times the l1 bound
            lo.append((m-z)//C)
            hi.append(-(-(m+z)//C))
        return min(lo),max(hi)
    for _ in range(3):
        boxes=[cover(i) for i in range(len(LOW))]
        for j,(lo,hi) in zip(LOW,boxes,strict=True):
            lo=max(lo,c[j]-rad[j])
            hi=min(hi,c[j]+rad[j])
            need(lo<=hi,"Disjoint constraints")
            c[j]=(lo+hi)//2
            rad[j]=hi-c[j]
    if extension is not None:
        return extension(seed,R,geo[0],bounds,c,rad)
    def span(a,b):
        return [down(a*TICK),up(b*TICK)]
    def coord(j):
        return span(arb(c[j]-rad[j])/Q,arb(c[j]+rad[j])/Q)
    def disk(i,k,sigma):
        # Propagate a rectangle for the retained series, then a tail disk.
        a,b=cover(i)
        u,v=cover(i+1)
        x=arb(a+b)/(2*Q)
        y=arb(u+v)/(2*Q)
        mid=abs(acb(x,y))
        fee=abs(acb(b-a,v-u))/(2*Q)+R*gas_tail(k,sigma)
        need(mid>fee,"Zero in disk")
        return mid-fee,mid+fee
    intervals={}
    n=len(LOW)
    for k,sigma in PROBES:
        (a,b),*vals=[disk(n+2*j,k,sigma) for j in range(4)]
        intervals[str(k)+"_"+str(sigma)]=[span((a/d).log(),(b/h).log()) for h,d in vals]
        n+=8
    sup=sum(arb(rad[j])*global_bound(M[j])/(Q**2) for j in LOW)
    fee=up(TICK*(sup+R*shells(14,1/arb(2).sqrt(),1)))+R*drift()
    a,b=coord(2)
    norm=down(TICK*(energy(seed)*(1+(arb(max(a,-b,0))/TICK)**2)).sqrt())
    return dict(seed=seed,mode10=coord(1),mode13=coord(2),contrasts=intervals,
                allowance=fee,norm=norm,simple=2*norm>fee)


def run():
    geo=chord()
    rows=targets()
    original=load("field271.json")
    need(original["unit"]==TICK and len(original["rows"])==8,"Population")
    out=[]
    for t in original["rows"]:
        x=tighten(geo,rows,t)
        print(x["seed"],x["simple"],x["contrasts"]["8_14"][-1],x["mode13"],flush=True)
        out.append(x)
    return dict(unit=TICK,rows=out)


if __name__=="__main__":
    save("tight271.json",encoded(run()),mode())
