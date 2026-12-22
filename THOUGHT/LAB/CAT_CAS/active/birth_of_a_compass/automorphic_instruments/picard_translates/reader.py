"""Outer intervals from direction inequalities with free complex coefficients.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from base_t import *
@lru_cache(None)
def harmonic(n,j):
    return acb(0,-arb(n).log()*j/4).exp()
def rows(packet,positive):
    return [(j,disk(v[:2]).conjugate(),arb(v[2])/Z)
            for j,v in zip(angles,packet,strict=True) if v and (not positive or j>0)]

def solve(r,n):
    X=[harmonic(n,j) for j,d,e in r]
    M=[]
    b=[]
    for x,(_,d,e) in zip(X,r):
        a=d*x
        c=a*x
        M.append([a.imag,a.real,c.imag,c.real])
        b.append(-d.imag)
    weights=[1/(e+arb("1e-6")) for j,d,e in r]
    W=arb_mat([[u*w for u in row] for w,row in zip(weights,M)])
    D=(W.transpose()*W).solve(W.transpose())
    P=acb(noise(2))
    Q=noise(1)
    for stepno in range(5):
        obs=[]
        for x,(_,d,e),f,w in zip(X,r,b,weights):
            h=1+x*(P+x*Q)
            eps=e*min(arb(4),abs(h).upper())
            if abs((d*h).imag)>eps:
                return None
            obs.append([(f+ball(eps))*w])
        y=D*arb_mat(obs)
        if any(not z.overlaps(y[j,0]) for j,z in enumerate((P.real,P.imag,Q.real,Q.imag))):
            return None
        def trim(v,i):
            return acb(v.real.intersection(y[i,0]),v.imag.intersection(y[i+1,0]))
        P,Q=trim(P,0),trim(Q,2)
        if abs(P)>2 or abs(Q)>1:
            return None
    return [rect(P),rect(Q)]
def read(packet,positive):
    r=rows(packet,positive)
    need(len(r)>=4,"insufficient")
    return dict(count=len(r),intact=all(not abs(d.imag)>e for _,d,e in r),
                models=[[n,*z] for n in range(3,21) if (z:=solve(r,n))])
if __name__=="__main__":
    protect(["directions"],"free")
    result=[[read(row,pos) for row in get("directions")] for pos in (False,True)]
    record("free",result)
    for data in result:
        print(sum(len(row["models"])==1 for row in data),sum(row["intact"] for row in data))
