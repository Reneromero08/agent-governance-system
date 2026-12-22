"""Evaluate point grids before projecting. No gamma evaluations here.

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
ctx.prec=1600
Y=[(arb(j)/64).exp() for j in idx]
step=10**96
def spatial(f):
    r=arb(get(f)["center"])
    A=table(f)
    C={p:v.mid() for p,v in A.items()}
    need(C[1,0]==1,"unit")
    sc=(arb.pi()*r/2).exp()
    coeff={}
    for m in range(1,16):
        for mu in reps(m):
            x,y=int(mu.real),int(mu.imag)
            amp=C[max(x,y),min(x,y)]
            need(abs(amp)<arb(2).sqrt()*m,"coefficient")
            arr=coeff.setdefault(m,[arb(0)]*9)
            for n,(j,l) in enumerate(grid):
                arr[n]+=amp*(c(x*j-y*l)+c(x*l+y*j))/4
    rows=[]
    for z in Y:
        p=[arb(0)]*9
        for m,amps in coeff.items():
            x=2*arb.pi()*arb(m).sqrt()*z
            if x>350:
                w=ball(sc*(-x).exp())
            else:
                w=acb(x).bessel_k(acb(0,r)).real*sc
            for l,a in enumerate(amps):
                p[l]+=z*a*w
        row=[integer(u*step) for u in p]
        need(all(abs(u*step-v)<1 for u,v in zip(p,row)),("absolute error",float(z),max(float(u.rad()*step) for u in p)))
        rows.append(row)
    return rows
if __name__=="__main__":
    for i,f in enumerate(paths):
        need(get(f)["center"]==centers()[i],"center")
        x=spatial(f)
        record("grid"+str(i),x)
        print(i,len(x)*9,flush=True)
