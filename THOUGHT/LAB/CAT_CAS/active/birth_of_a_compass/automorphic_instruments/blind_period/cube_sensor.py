"""Sample actual translated eta products on both sides of the critical line.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from cube_grid import *
from random import SystemRandom


def measure(d):
    # DFT of the unit indicator by inclusion-exclusion, also valid at d=1.
    primes=[p for p in (2,3,5,7,13) if d%p==0]
    w=[prod((p-1 if l%p==0 else -1) for p in primes) for l in range(d)]
    b=1/(R(23).sqrt()*d)
    c=2*R.pi()*b
    a=c*R(1).cos()
    n=0
    while c*(R(n+1)/40).exp()<260:
        n+=1
    v=(R(n+1)/40).exp()
    r=(R(2)/40-c*v*((R(1)/40).exp()-1)).exp()
    need(r<1 and (1-(-v*c).exp())**3>R(".5"),"endpoint")
    tail=16*d*d*v**2*(-c*v).exp()/(40*(1-r))
    edge=8*d*d/(a**2*(1-(-a).exp())**3)

    def at(y):
        # Terms l and d-l are conjugate by periodicity and real Fourier data.
        u=R(0)
        for l in range(d//2+1):
            z=C(R(l)/d,y)
            t=(z.modular_eta()*(23*z).modular_eta()).real
            u+=w[l]*t*(1 if l==0 or 2*l==d else 2)
        return u/d
    xs=[b.log()+R(i)/40 for i in range(-n,n+1)]
    values=[at(x.exp())/40 for x in xs]
    parts=[R("1.75"),R("-.75"),R(".5")]
    amps=[[f*(x*s).exp() for s in parts] for f,x in zip(values,xs)]
    out=[]
    for t in places():
        y=[C(0),C(0),C(0)]
        for x,row in zip(xs,amps):
            phase=C(0,t*x).exp()
            for l in range(3):
                y[l]+=row[l]*phase
        err=tail+2*edge*t.exp()/((R.pi()*80).exp()-1)
        for l,s in enumerate(parts):
            e=R(0,(err*(b.log()*s).exp()).upper())
            y[l]+=C(e,e)
        out.append([emit(y[0]),emit(y[1].conjugate()),emit(y[2]),emit(y[2].conjugate())])
    print("integrated",d,2*n+1,flush=True)
    return out


if __name__=="__main__":
    key=[prod(bits(m)) for m in range(16)]+[13,26,39,65,91]
    if Path("masks.json").exists():
        actual=load("masks")
        need(sorted(key)==sorted(actual),"roster")
        key=actual
    else:
        SystemRandom().shuffle(key)
        save("masks",key)
    save("cube",[measure(d) for d in key])
