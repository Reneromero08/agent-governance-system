"""Reconstruct unknown oldform coordinates, then predict off-line complex values.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
"""
from design import *
def snap(x):
    m=(2*x.real).unique_fmpz()
    z=(4*x.imag*x.imag).unique_fmpz()
    need(m is not None and z is not None and abs(m)<=12 and 0<=z<=24,"alphabet")
    if z:
        need(abs(x.imag)>0,"orientation")
    r=int(z)*(1 if x.imag>0 else -1)
    y=acb(int(m),arb(abs(r)).sqrt()*((r>0)-(r<0)))/2
    need(x.overlaps(y),"lattice")
    return [int(m),r],y
@lru_cache(None)
def mellin(coeff,n,e):
    h=2*pi/arb(n).sqrt()
    s=held
    ans=[]
    for z in (s,2-s):
        ans.append(sum(coeff[j]*acb(h*j)**(-z)*acb(h*j).gamma_upper(z)
                       for j in range(1,len(coeff))))
    return [(ans[i]+e*ans[1-i]+delta("1e-55"))*h**z/z.gamma()
            for i,z in enumerate((s,2-s))]
def process(r,t,q,replies):
    n,p,a,e=r["N"],r["p"],r["trace"],r["eps"]
    need(q==choose(t,r) and a==q["a"],"sealed design")
    A=lift(t,p,a)
    b,c=[probes(p,A,j) for j in q["js"]]
    x,y=[readball(z) for z in replies]
    d=det(b,c)
    x-=b[0]
    y-=c[0]
    u=(x*c[2]-y*b[2])/d
    v=(y*b[1]-x*c[1])/d
    raw=[writeball(u),writeball(v)]
    iu,u=snap(u)
    iv,v=snap(v)
    f=[acb(1),u,v]
    degree=2 if iv!=[0,0] else int(iu!=[0,0])
    Q=[f[degree-j]*arb(p)**(2*j-degree) for j in range(degree+1)]
    def proportional(d):
        h=[Q[j]-Q[0]*d[j] for j in range(len(Q))]
        need(all(abs(z)>arb("1e-16") or z.is_zero() for z in h),"exact category")
        return all(z.is_zero() for z in h)
    mode="scalar" if proportional(f) else ("dual" if proportional([z.conjugate() for z in f]) else "neither")
    L=mellin(tuple(A),n,e)
    pred=[]
    for i,s in enumerate((held,2-held)):
        w=acb(p)**(-s)
        pred.append(writeball(L[i]*(1+u*w+v*w*w)))
    return dict(N=n,p=p,a=a,e=e,B=r["B"],raw=raw,u=iu,v=iv,level=n*p**degree,mode=mode,L=pred)
if __name__=="__main__":
    protect(["resolved","masked","queries","reply"],"prediction")
    data=[process(w["primitive"],t,q,h) for w,t,q,h in zip(
        get("resolved"),get("masked"),get("queries"),get("reply"),strict=True)]
    record("prediction",data)
    print("predictions",len(data))
