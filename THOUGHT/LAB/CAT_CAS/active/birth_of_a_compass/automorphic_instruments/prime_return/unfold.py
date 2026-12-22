"""Spatial measurements from the independently recovered raw spectrum.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
from base import *

def check():
    slope=R(".28")
    need(2*R.pi()/R(503).sqrt()>slope and R(1).cos()*slope>R(".15"),"scale")
    # Integral on either edge, folded using the proven theta decay.
    bound=4*R(2).exp()*120/R(".15")**6/slope**2
    alias=2*bound/((48*R.pi()).exp()-1)
    y=R(6).exp()
    need((R(1)/24).exp()-1>R(".04"),"mesh")
    cutoff=8*y**6*slope**3*(-slope*y).exp()
    X=slope*769
    need(((R(770)/769)**4*(-slope/2).exp())<R(".9"),"series")
    series=130*769*X**3*(-X).exp()
    point=10*769*(X/2)**3*(-X/2).exp()
    need(point<R("1e-34") and alias+cutoff+series<R("1e-29"),"fees")
    print("alias",alias.str(5),"end",cutoff.str(5),"point",point.str(5))
def integrate(d,h,model,N=768,stop=144):
    H=2*R.pi()/R(d).sqrt()
    weights=Mat([[R(x) for x in row] for row in model["waves"]])
    need(weights.ncols()==N,"shells")
    mesh=[(R(i)/24).exp() for i in range(stop+1)]+[R(".5"),R(2)]
    def bank(y):
        a=H*y
        e=(-a).exp()
        v=R(1)
        f=y.sqrt()*a**h
        row=[]
        for j in range(1,N+1):
            v*=e
            row.append(v*j**h*f)
        return row
    measurements=weights*Mat([bank(y) for y in mesh]).transpose()
    def kernel(s):
        u=s-R(".5")
        return [((u*i/24).exp()+(-u*i/24).exp())/(24 if i else 48) for i in range(stop+1)]
    ks=list(map(kernel,times))
    out=[]
    for row in measurements.tolist():
        a,b=[box(x,R("1e-34")) for x in row[-2:]]
        need(a.overlaps(b),"reciprocal check")
        values=[]
        for s,K in zip(times,ks):
            f=sum(x*z for x,z in zip(row,K))
            v=disk(f,R("1e-29"))*(H.log()*s).exp()/(s+h).gamma()
            values.append(put(v))
        out.append(dict(half=pack(a),twice=pack(b),L=values))
    return out
if __name__=="__main__":
    guard(["secret","trace"],"spatial")
    check()
    save("spatial",[integrate(d,h,m) for (d,h),m in zip(load("secret"),load("trace"),strict=True)])
