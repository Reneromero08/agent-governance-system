"""Separate local-product comparison at nine complex heights.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
"""
from codec import *

def prime(p):
    return p>1 and all(p%k for k in range(2,isqrt(p)+1))

def coeff(path):
    raw=get(path)
    return {(x,y):unpack([l*Z//raw["scale"],-(-u*Z//raw["scale"])]) for x,y,l,u in raw["rows"]}

def factors(n):
    W=[coeff(p) for p in ["../picard_transport/odd","../picard_mixture/odd","../picard_unpaired/odd"]]
    C=[coeff(p) for p in ["../picard_pair/even","../picard_mixture/second","../picard_unpaired/cosine"]]
    d=[]
    for i,c in enumerate(C):
        a,b,p=(2,1,5) if i<2 else (4,1,17)
        d.append((c[a,b]**2-c[p,0]).sqrt())
    # Distinct representatives in a symmetric quadrant.
    out=[]
    for a in range(1,23):
        for b in range(a+1):
            q=a*a+b*b
            if q>484 or not (prime(q) or (b==0 and prime(a) and a%4==3)):
                continue
            for sign in ([1,-1] if 0<b<a else [1]):
                traces=[]
                for i in range(3):
                    c=C[i][a,b]
                    h=sign*d[i]*W[i].get((a,b),arb(0))
                    traces.extend([c+h,c-h])
                angle=sign*(arb(b)/a).atan()
                out.append((arb(q).log()/2,angle*n,traces))
    return out

def missed():
    # Explicit degree-four upper bound past p=10000.
    t=arb(2)/10000**2
    for p in range(2,10001):
        if not prime(p):
            continue
        q=p if p%4!=3 else p**2
        if q>484:
            t+=(2 if p%4==1 else 1)*2/(q**3-1)
    return t.exp()-1

def evaluate(j,parts):
    vals=[acb(1)]*6
    for log,ang,cs in parts:
        z=acb(-7*log,-j*log/2-ang).exp()
        vals=[v/(1-c*z+z*z) for c,v in zip(cs,vals)]
    return vals

if __name__=="__main__":
    key=get("secret")
    raw=get("gas")
    parts=factors(key["n"])
    tail=missed()
    worst=0
    rejected=0
    steps=[-4800,-1151,-37,-1,0,1,37,1151,4800]
    for j in steps:
        vals=evaluate(j,parts)
        for h,obs in zip(key["ids"],raw["values"],strict=True):
            mask={8:1,9:7}.get(h,h)
            terms=[]
            for i,m in enumerate(key["masses"]):
                if mask>>i&1:
                    k=2*i+int(key["sign"][i]<0)
                    if h>=8 and i==0:
                        terms.extend([(m,vals[k]),(2*m,vals[k^1])])
                    else:
                        terms.append((3*m,vals[k]))
            total=sum(m for m,_ in terms)
            z=sum(m*v for m,v in terms)/total
            budget=sum(m*abs(v) for m,v in terms)*tail/total+arb(raw["radius"])/Z
            diff=abs(z-disk(obs[j+J]))
            need(not diff>budget,"incompatible Euler value")
            worst=max(worst,up(diff))
            rejected+=int(abs(z-disk(obs[J-j]))>budget)
    need(rejected>0,"time reversal")
    out=dict(checks=9*len(steps),missing=up(tail),factors=len(parts),largest_upper=worst,
             heights=steps,wrong_sign_rejected=rejected)
    record("euler",out)
    print(out)
